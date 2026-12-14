//! PUCT search and self-play over many games at once.
//!
//! Each game runs its own search. A game descends its tree until it reaches a
//! position the network has not seen, then waits. [`SelfPlay::step`] collects
//! one such position from every game, evaluates them in one batch, and hands
//! each game its result. Search within a game is sequential, so the batch size
//! is the number of games in parallel.
//!
//! With `Config::reuse` on, the subtree of the move played is kept for the
//! next search, so its visits count towards that search's simulations.
//!
//! A node's value is from the view of the player who moved into it, so a
//! parent picks the child with the highest value.
//!
//! With `Config::analysis` on, each new position goes through the inferior
//! cell analysis first: [`analyse`] at the root, and [`analyse_after`] from
//! the parent's filled-in position below it. The network sees the
//! filled-in position, only undominated moves become children, and a
//! position the analysis decides is scored exactly without the network. A
//! game ends as soon as its current position is decided.

use rand::rngs::SmallRng;
use rand::{Rng, SeedableRng};
use rand_distr::{Distribution, Gamma};
use rayon::prelude::*;

use crate::analysis::{analyse, analyse_after, Analysis};
use crate::board::{bit, BitIter, Bits, Board, Colour, Position};
use crate::records::Records;

pub type Error = Box<dyn std::error::Error + Send + Sync>;

/// A network: policy logits and a value for each position.
pub trait Evaluator {
    /// For each position, writes the policy logits over cells in canonical
    /// order into `logits` (`positions.len() * cells` values), and the value
    /// for the player to move, in [-1, 1], into `values`. Only the logits of
    /// empty cells are read.
    fn evaluate(&mut self, positions: &[Position], logits: &mut Vec<f32>, values: &mut Vec<f32>) -> Result<(), Error>;
}

/// Equal logits and a value of 0 for every position.
pub struct Uniform;

impl Evaluator for Uniform {
    fn evaluate(&mut self, positions: &[Position], logits: &mut Vec<f32>, values: &mut Vec<f32>) -> Result<(), Error> {
        let cells = positions.first().map_or(0, |p| p.geometry().cells);
        logits.clear();
        logits.resize(positions.len() * cells, 0.0);
        values.clear();
        values.resize(positions.len(), 0.0);
        Ok(())
    }
}

#[derive(Clone, Debug)]
pub struct Config {
    /// Simulations per move, counting the evaluation of the root.
    pub simulations: u32,
    pub c_puct: f32,
    /// Dirichlet noise added to the root priors. A fraction of 0 turns it off.
    pub dirichlet_alpha: f32,
    pub dirichlet_fraction: f32,
    /// Moves at the start of each game chosen in proportion to visit counts.
    /// Later moves take the most visited child.
    pub temperature_moves: u32,
    /// Run the inferior cell analysis on each new position.
    pub analysis: bool,
    /// Keep the subtree of the move played. The next search then runs until
    /// its root has `simulations` visits, counting the kept ones, but always
    /// runs at least a quarter of them afresh so that the root noise matters.
    pub reuse: bool,
}

impl Config {
    /// Defaults for a board size. The noise alpha is about 10 divided by the
    /// number of moves, as in AlphaZero.
    pub fn for_size(size: usize) -> Config {
        let cells = (size * size) as f32;
        Config {
            simulations: 200,
            c_puct: 1.5,
            dirichlet_alpha: (10.0 / cells).min(1.0),
            dirichlet_fraction: 0.25,
            temperature_moves: (size * size / 8).max(1) as u32,
            analysis: true,
            reuse: true,
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct Node {
    first_child: u32,
    /// Index of the node's filled-in position in `Game::filled`, once expanded.
    filled: u32,
    prior: f32,
    value_sum: f32,
    visits: u32,
    cell: u8,
    num_children: u8,
}

impl Node {
    fn new(cell: usize, prior: f32) -> Node {
        Node { first_child: 0, filled: 0, prior, value_sum: 0.0, visits: 0, cell: cell as u8, num_children: 0 }
    }
}

struct Sample {
    /// The position the network saw: filled in, if the analysis is on.
    position: Position,
    policy: Vec<f32>,
    /// Canonical cells searched.
    moves: Bits,
    to_play: Colour,
}

/// What a game needs next.
pub enum Step {
    /// The network's output for this position, passed to [`Game::receive`].
    /// With the analysis on, the position is filled in.
    Evaluate(Position),
    /// The game is over.
    Finished,
}

/// One game and its search tree.
pub struct Game {
    board: Board,
    nodes: Vec<Node>,
    path: Vec<u32>,
    leaf: Option<(Board, Analysis)>,
    filled: Vec<Position>,
    root: Option<Analysis>,
    winner: Option<Colour>,
    /// Simulations run in this search, not counting visits kept from the last.
    simulations: u32,
    moves: u32,
    samples: Vec<Sample>,
    rng: SmallRng,
}

impl Game {
    pub fn new(board: Board, seed: u64) -> Game {
        Game {
            board,
            nodes: vec![Node::new(0, 1.0)],
            path: Vec::new(),
            leaf: None,
            filled: Vec::new(),
            root: None,
            winner: None,
            simulations: 0,
            moves: 0,
            samples: Vec::new(),
            rng: SmallRng::seed_from_u64(seed),
        }
    }

    pub fn board(&self) -> &Board {
        &self.board
    }

    /// Starts a new game on an empty board.
    pub fn reset(&mut self) {
        self.board = Board::new(self.board.size());
        self.samples.clear();
        self.moves = 0;
        self.winner = None;
        self.clear_tree();
    }

    fn clear_tree(&mut self) {
        self.nodes.clear();
        self.nodes.push(Node::new(0, 1.0));
        self.filled.clear();
        self.simulations = 0;
        self.leaf = None;
        self.root = None;
    }

    /// The winner, once the game is over or the analysis has decided it.
    pub fn winner(&self) -> Option<Colour> {
        self.winner
    }

    fn analysis(board: &Board, config: &Config) -> Analysis {
        let position = board.position();
        if config.analysis {
            analyse(&position)
        } else {
            Analysis::none(&position)
        }
    }

    /// Analyses the root if needed. Returns false if the game is over.
    fn prepare_root(&mut self, config: &Config) -> bool {
        if self.winner.is_none() {
            self.winner = self.board.winner();
        }
        if self.winner.is_none() && self.root.is_none() {
            let a = Game::analysis(&self.board, config);
            let me = self.board.to_play();
            match a.decided {
                Some(true) => self.winner = Some(me),
                Some(false) => self.winner = Some(me.other()),
                None => self.root = Some(a),
            }
        }
        self.winner.is_none()
    }

    /// Runs the search until it needs the network or the game is over. Plays a
    /// move each time a search finishes.
    pub fn advance(&mut self, config: &Config) -> Step {
        loop {
            if !self.prepare_root(config) {
                return Step::Finished;
            }
            match self.simulate(config) {
                Some(position) => return Step::Evaluate(position),
                None => self.play_move(config),
            }
        }
    }

    /// Runs simulations until one needs the network, which returns its
    /// position, or the search is complete, which returns None. The search is
    /// complete when the root has `config.simulations` visits and at least a
    /// quarter of them came from this search.
    fn simulate(&mut self, config: &Config) -> Option<Position> {
        loop {
            let root = &self.nodes[0];
            if root.num_children > 0
                && root.visits >= config.simulations
                && self.simulations >= config.simulations.div_ceil(4)
            {
                return None;
            }
            let mut board = self.board.clone();
            let mut idx = 0;
            let (mut parent, mut canonical_move) = (0, 0);
            self.path.clear();
            self.path.push(0);
            while self.nodes[idx].num_children > 0 && board.winner().is_none() {
                parent = idx;
                idx = self.select_child(idx, config.c_puct);
                let cell = self.nodes[idx].cell as usize;
                canonical_move = board.canonical_cell(cell);
                board.play(cell);
                self.path.push(idx as u32);
            }
            if board.winner().is_some() {
                // The player who moved into the leaf has won.
                self.backup(1.0);
                self.simulations += 1;
                continue;
            }
            let a = if idx == 0 {
                self.root.expect("root not analysed")
            } else if config.analysis {
                analyse_after(&self.filled[self.nodes[parent].filled as usize], canonical_move)
            } else {
                Analysis::none(&board.position())
            };
            if let Some(to_play_wins) = a.decided {
                self.backup(if to_play_wins { -1.0 } else { 1.0 });
                self.simulations += 1;
                continue;
            }
            self.leaf = Some((board, a));
            return Some(a.filled);
        }
    }

    /// Takes the network's output for the position from the last
    /// [`Game::advance`]: logits over canonical cells, and the value for the
    /// player to move.
    pub fn receive(&mut self, logits: &[f32], value: f32, config: &Config) {
        let (board, a) = self.leaf.take().expect("no position waiting for evaluation");
        let moves = a.moves;
        let idx = *self.path.last().unwrap() as usize;
        let first = self.nodes.len();
        self.filled.push(a.filled);

        // `moves` holds canonical cells; children hold real cells.
        let max = BitIter(moves).map(|c| logits[c]).fold(f32::NEG_INFINITY, f32::max);
        let mut total = 0.0;
        for c in BitIter(moves) {
            let p = (logits[c] - max).exp();
            total += p;
            self.nodes.push(Node::new(board.canonical_cell(c), p));
        }
        let children = &mut self.nodes[first..];
        for child in children.iter_mut() {
            child.prior /= total;
        }
        let count = (self.nodes.len() - first) as u8;
        let node = &mut self.nodes[idx];
        node.first_child = first as u32;
        node.num_children = count;
        node.filled = (self.filled.len() - 1) as u32;
        if idx == 0 {
            self.add_noise(config);
        }

        self.backup(-value);
        self.simulations += 1;
    }

    /// Mixes Dirichlet noise into the priors of the root's children.
    fn add_noise(&mut self, config: &Config) {
        if config.dirichlet_fraction <= 0.0 {
            return;
        }
        let root = self.nodes[0];
        let first = root.first_child as usize;
        let children = &mut self.nodes[first..first + root.num_children as usize];
        let gamma = Gamma::new(config.dirichlet_alpha, 1.0).expect("dirichlet_alpha must be positive");
        let noise: Vec<f32> = (0..children.len()).map(|_| gamma.sample(&mut self.rng)).collect();
        let sum: f32 = noise.iter().sum();
        if sum > 0.0 {
            let frac = config.dirichlet_fraction;
            for (child, n) in children.iter_mut().zip(noise) {
                child.prior = (1.0 - frac) * child.prior + frac * n / sum;
            }
        }
    }

    /// Makes node `idx`, a child of the root, the new root, keeping its
    /// subtree. The board must already have the child's move played.
    fn reuse_subtree(&mut self, idx: usize, config: &Config) {
        // Copy the subtree breadth first, so each node's children stay together.
        let mut nodes = Vec::with_capacity(self.nodes.len());
        let mut filled = Vec::with_capacity(self.filled.len());
        nodes.push(self.nodes[idx]);
        let mut i = 0;
        while i < nodes.len() {
            let node = nodes[i];
            if node.num_children > 0 {
                let first = node.first_child as usize;
                nodes[i].first_child = nodes.len() as u32;
                nodes[i].filled = filled.len() as u32;
                filled.push(self.filled[node.filled as usize]);
                nodes.extend_from_slice(&self.nodes[first..first + node.num_children as usize]);
            }
            i += 1;
        }
        let root = nodes[0];
        let first = root.first_child as usize;
        let moves = nodes[first..first + root.num_children as usize]
            .iter()
            .fold(0, |m, c| m | bit(self.board.canonical_cell(c.cell as usize)));
        self.root = Some(Analysis { filled: filled[0], moves, decided: None, dead: 0, captured: 0 });
        self.nodes = nodes;
        self.filled = filled;
        self.simulations = 0;
        self.leaf = None;
        self.add_noise(config);
    }

    fn select_child(&self, idx: usize, c_puct: f32) -> usize {
        let parent = &self.nodes[idx];
        let scale = c_puct * (parent.visits as f32).sqrt();
        let first = parent.first_child as usize;
        let mut best = first;
        let mut best_score = f32::NEG_INFINITY;
        for (i, child) in self.nodes[first..first + parent.num_children as usize].iter().enumerate() {
            let q = if child.visits > 0 { child.value_sum / child.visits as f32 } else { 0.0 };
            let score = q + scale * child.prior / (1 + child.visits) as f32;
            if score > best_score {
                best_score = score;
                best = first + i;
            }
        }
        best
    }

    /// Adds `value` to the last node on the path and alternates its sign going up.
    fn backup(&mut self, mut value: f32) {
        for &i in self.path.iter().rev() {
            let node = &mut self.nodes[i as usize];
            node.visits += 1;
            node.value_sum += value;
            value = -value;
        }
    }

    /// Visit counts of the root's children, by real cell.
    pub fn root_visits(&self) -> Vec<(usize, u32)> {
        let root = &self.nodes[0];
        let first = root.first_child as usize;
        self.nodes[first..first + root.num_children as usize].iter().map(|c| (c.cell as usize, c.visits)).collect()
    }

    fn play_move(&mut self, config: &Config) {
        let root = self.nodes[0];
        let first = root.first_child as usize;
        let children = &self.nodes[first..first + root.num_children as usize];
        let total: u32 = children.iter().map(|c| c.visits).sum();
        // With one simulation no child has been visited, so use the priors.
        let weight = |c: &Node| if total > 0 { c.visits as f32 / total as f32 } else { c.prior };

        let cells = self.board.geometry().cells;
        let mut policy = vec![0.0; cells];
        for c in children {
            policy[self.board.canonical_cell(c.cell as usize)] = weight(c);
        }
        let root = self.root.expect("root not analysed");
        self.samples.push(Sample { position: root.filled, policy, moves: root.moves, to_play: self.board.to_play() });

        let pick = if self.moves < config.temperature_moves {
            let mut r = self.rng.gen::<f32>();
            let mut pick = children.len() - 1;
            for (i, c) in children.iter().enumerate() {
                r -= weight(c);
                if r < 0.0 {
                    pick = i;
                    break;
                }
            }
            pick
        } else {
            // max_by_key keeps the last maximum; reverse so ties go to the first.
            children.iter().enumerate().rev().max_by_key(|(_, c)| c.visits).unwrap().0
        };
        let chosen = first + pick;
        self.board.play(self.nodes[chosen].cell as usize);
        self.moves += 1;
        if config.reuse && self.nodes[chosen].num_children > 0 {
            self.reuse_subtree(chosen, config);
        } else {
            self.clear_tree();
        }
    }

    /// Appends the finished game's samples, each valued +1 if the player to
    /// move went on to win and -1 if not.
    pub fn write_samples(&self, records: &mut Records) {
        let winner = self.winner.expect("game is not over");
        for s in &self.samples {
            records.push(&s.position, &s.policy, s.moves, if s.to_play == winner { 1.0 } else { -1.0 });
        }
    }
}

/// Searches one position and returns the visit count of each move, by real
/// cell. Returns no moves if the game is over or the analysis decides it.
pub fn search(board: &Board, config: &Config, evaluator: &mut impl Evaluator) -> Result<Vec<(usize, u32)>, Error> {
    let mut game = Game::new(board.clone(), 0);
    if !game.prepare_root(config) {
        return Ok(Vec::new());
    }
    let (mut logits, mut values) = (Vec::new(), Vec::new());
    while let Some(p) = game.simulate(config) {
        evaluator.evaluate(&[p], &mut logits, &mut values)?;
        game.receive(&logits, values[0], config);
    }
    Ok(game.root_visits())
}

/// A distinct seed for each game slot and run seed.
fn game_seed(seed: u64, slot: usize) -> u64 {
    seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (slot as u64 + 1).wrapping_mul(0xD1B5_4A32_D192_ED03)
}

/// Plays a fixed number of games, `parallel` at a time.
pub struct SelfPlay {
    config: Config,
    games: Vec<Game>,
    active: Vec<bool>,
    /// Each waiting game's index in `positions`.
    waiting: Vec<Option<usize>>,
    started: usize,
    target: usize,
    records: Records,
    positions: Vec<Position>,
    logits: Vec<f32>,
    values: Vec<f32>,
    pub games_finished: usize,
    pub evaluations: u64,
}

impl SelfPlay {
    /// With `graphs` set, the records also hold each sample's
    /// [`DualGraph`](crate::graph::DualGraph).
    pub fn new(size: usize, config: Config, parallel: usize, games: usize, seed: u64, graphs: bool) -> SelfPlay {
        let parallel = parallel.min(games).max(1);
        SelfPlay {
            config,
            games: (0..parallel).map(|i| Game::new(Board::new(size), game_seed(seed, i))).collect(),
            active: vec![true; parallel],
            waiting: vec![None; parallel],
            started: parallel,
            target: games,
            records: Records::new(size, graphs),
            positions: Vec::new(),
            logits: Vec::new(),
            values: Vec::new(),
            games_finished: 0,
            evaluations: 0,
        }
    }

    /// Evaluates the waiting positions in one batch, then, in one parallel
    /// pass, hands each game its result and advances it to its next
    /// evaluation. Returns false once all games are finished.
    pub fn step(&mut self, evaluator: &mut impl Evaluator) -> Result<bool, Error> {
        let cells = self.positions.first().map_or(0, |p| p.geometry().cells);
        if !self.positions.is_empty() {
            evaluator.evaluate(&self.positions, &mut self.logits, &mut self.values)?;
            self.evaluations += self.positions.len() as u64;
        }
        let (logits, values, config) = (&self.logits, &self.values, &self.config);
        let steps: Vec<Option<Step>> = self
            .games
            .par_iter_mut()
            .zip(&mut self.waiting)
            .zip(&self.active)
            .map(|((g, w), &active)| {
                if let Some(k) = w.take() {
                    g.receive(&logits[k * cells..(k + 1) * cells], values[k], config);
                }
                active.then(|| g.advance(config))
            })
            .collect();

        self.positions.clear();
        for (i, step) in steps.into_iter().enumerate() {
            match step {
                Some(Step::Evaluate(p)) => {
                    self.waiting[i] = Some(self.positions.len());
                    self.positions.push(p);
                }
                Some(Step::Finished) => {
                    self.games[i].write_samples(&mut self.records);
                    self.games_finished += 1;
                    if self.started < self.target {
                        self.games[i].reset();
                        self.started += 1;
                    } else {
                        self.active[i] = false;
                    }
                }
                None => {}
            }
        }
        Ok(!self.positions.is_empty() || self.active.contains(&true))
    }

    /// The samples of the games finished since the last call.
    pub fn take_records(&mut self) -> Records {
        let fresh = Records::new(self.records.size, self.records.graphs.is_some());
        std::mem::replace(&mut self.records, fresh)
    }

    pub fn records(&self) -> &Records {
        &self.records
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Checks the tree between simulations: each expanded node has one visit
    /// for its own evaluation plus its children's, and the root's children are
    /// the root analysis's moves.
    fn check_tree(game: &Game) {
        for (i, node) in game.nodes.iter().enumerate() {
            if node.num_children > 0 {
                let first = node.first_child as usize;
                assert!(first > i);
                let children = &game.nodes[first..first + node.num_children as usize];
                assert_eq!(node.visits, 1 + children.iter().map(|c| c.visits).sum::<u32>(), "node {i}");
            }
        }
        let (Some(root), position) = (game.root, game.board.position()) else { return };
        assert_eq!(root.filled.mine & position.mine, position.mine);
        assert_eq!(root.filled.theirs & position.theirs, position.theirs);
        assert_eq!(root.moves & !root.filled.empty(), 0, "a move on a filled cell");
        let node = game.nodes[0];
        if node.num_children > 0 {
            let first = node.first_child as usize;
            let cells = game.nodes[first..first + node.num_children as usize]
                .iter()
                .fold(0, |m, c| m | bit(game.board.canonical_cell(c.cell as usize)));
            assert_eq!(cells, root.moves);
        }
    }

    #[test]
    fn reused_trees_stay_consistent() {
        for size in [4, 5, 6] {
            let config = Config { simulations: 40, ..Config::for_size(size) };
            for seed in 0..5 {
                let mut game = Game::new(Board::new(size), seed);
                let (mut logits, mut values) = (Vec::new(), Vec::new());
                let mut reused = 0;
                while let Step::Evaluate(p) = game.advance(&config) {
                    check_tree(&game);
                    if game.simulations == 0 && game.nodes[0].visits > 0 {
                        reused += 1;
                    }
                    Uniform.evaluate(&[p], &mut logits, &mut values).unwrap();
                    game.receive(&logits, values[0], &config);
                }
                assert!(game.winner().is_some());
                assert!(reused > 0, "size {size} seed {seed}: no subtree was kept");
            }
        }
    }
}
