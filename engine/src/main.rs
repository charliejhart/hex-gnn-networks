//! Plays self-play games with a TorchScript network and writes the samples,
//! plays two networks against each other, or plays over GTP.

use std::path::PathBuf;
use std::time::Instant;

use hex_selfplay::board::Position;
use hex_selfplay::gtp::Gtp;
use hex_selfplay::mcts::{Config, Error, Evaluator, Match, SelfPlay, Uniform};
use hex_selfplay::net::{Input, TorchNet};

const USAGE: &str = "\
Usage: hex-selfplay --out DIR [options]
       hex-selfplay --opponent PATH|uniform [options]
       hex-selfplay gtp [options]

Plays self-play games and writes training samples to DIR as .npy chunks.
With --opponent, plays --model against the opponent instead and prints the
result as one line of JSON, from --model's side. The games come in pairs
that start from the same first move with the colours swapped, and neither
side uses noise or chooses moves at random.
With gtp, plays --model over GTP on standard input and output, for example
against MoHex. Each move is one search of --simulations, without noise.

  --model PATH          TorchScript network (default: uniform priors, value 0)
  --input grid|graph|dual  the network's input kind (default grid)
  --device cpu|cuda     where the network runs (default cuda if available)
  --size N              board size, 1 to 11 (default 9)
  --games N             games to play (default 1000)
  --parallel N          games played at once, the batch size (default 256)
  --simulations N       simulations per move (default 200)
  --c-puct X            exploration constant (default 1.5)
  --dirichlet-alpha X   root noise alpha (default 10 / cells)
  --dirichlet-fraction X  share of root priors from noise (default 0.25)
  --temperature-moves N opening moves chosen by visit share (default cells / 8)
  --chunk-games N       games per output chunk (default 100)
  --analysis on|off     fill in dead and captured cells, prune dominated
                        moves and end decided games (default on)
  --reuse on|off        keep the subtree of each move played (default on)
  --swap on|off         play with the swap rule (default on)
  --opponent PATH|uniform  play a match against this network
  --opponent-input grid|graph|dual  the opponent's input kind (default --input)
  --seed N              random seed (default 0)
";

struct Args {
    gtp: bool,
    out: Option<PathBuf>,
    model: Option<PathBuf>,
    input: Input,
    opponent: Option<PathBuf>,
    opponent_input: Input,
    device: tch::Device,
    size: usize,
    games: usize,
    parallel: usize,
    chunk_games: usize,
    seed: u64,
    config: Config,
}

fn parse_args() -> Result<Args, Error> {
    let mut raw: Vec<String> = std::env::args().skip(1).collect();
    let gtp = raw.first().is_some_and(|a| a == "gtp");
    if gtp {
        raw.remove(0);
    }
    if raw.iter().any(|a| a == "-h" || a == "--help") {
        print!("{USAGE}");
        std::process::exit(0);
    }
    let mut pairs = std::collections::HashMap::new();
    let mut it = raw.into_iter();
    while let Some(key) = it.next() {
        let name = key.strip_prefix("--").ok_or_else(|| format!("unexpected argument {key:?}\n\n{USAGE}"))?;
        let value = it.next().ok_or_else(|| format!("{key} needs a value"))?;
        pairs.insert(name.to_string(), value);
    }
    let mut take = |name: &str| pairs.remove(name);
    fn num<T: std::str::FromStr>(name: &str, v: Option<String>, default: T) -> Result<T, Error> {
        match v {
            None => Ok(default),
            Some(s) => s.parse().map_err(|_| format!("--{name}: cannot parse {s:?}").into()),
        }
    }

    fn switch(name: &str, v: Option<String>) -> Result<bool, Error> {
        match v.as_deref() {
            None | Some("on") => Ok(true),
            Some("off") => Ok(false),
            Some(other) => Err(format!("--{name} must be on or off, not {other:?}").into()),
        }
    }

    let size = num("size", take("size"), 9usize)?;
    if !(1..=hex_selfplay::board::MAX_SIZE).contains(&size) {
        return Err(format!("--size must be 1 to {}", hex_selfplay::board::MAX_SIZE).into());
    }
    let defaults = Config::for_size(size);
    let config = Config {
        simulations: num("simulations", take("simulations"), defaults.simulations)?,
        c_puct: num("c-puct", take("c-puct"), defaults.c_puct)?,
        dirichlet_alpha: num("dirichlet-alpha", take("dirichlet-alpha"), defaults.dirichlet_alpha)?,
        dirichlet_fraction: num("dirichlet-fraction", take("dirichlet-fraction"), defaults.dirichlet_fraction)?,
        temperature_moves: num("temperature-moves", take("temperature-moves"), defaults.temperature_moves)?,
        analysis: switch("analysis", take("analysis"))?,
        reuse: switch("reuse", take("reuse"))?,
        swap: switch("swap", take("swap"))?,
    };
    fn input_kind(name: &str, v: Option<String>, default: Input) -> Result<Input, Error> {
        match v.as_deref() {
            None => Ok(default),
            Some("grid") => Ok(Input::Grid),
            Some("graph") => Ok(Input::Graph),
            Some("dual") => Ok(Input::Dual),
            Some(other) => Err(format!("--{name} must be grid, graph or dual, not {other:?}").into()),
        }
    }
    let input = input_kind("input", take("input"), Input::Grid)?;
    let opponent_input = input_kind("opponent-input", take("opponent-input"), input)?;
    let device = match take("device").as_deref() {
        None => tch::Device::cuda_if_available(),
        Some("cpu") => tch::Device::Cpu,
        Some("cuda") => tch::Device::Cuda(0),
        Some(other) => return Err(format!("--device must be cpu or cuda, not {other:?}").into()),
    };
    let args = Args {
        gtp,
        out: take("out").map(PathBuf::from),
        model: take("model").map(PathBuf::from),
        input,
        opponent: take("opponent").map(PathBuf::from),
        opponent_input,
        device,
        size,
        games: num("games", take("games"), 1000)?,
        parallel: num("parallel", take("parallel"), 256)?,
        chunk_games: num("chunk-games", take("chunk-games"), 100)?,
        seed: num("seed", take("seed"), 0)?,
        config,
    };
    if let Some(unknown) = pairs.keys().next() {
        return Err(format!("unknown option --{unknown}\n\n{USAGE}").into());
    }
    if !args.gtp && args.out.is_none() && args.opponent.is_none() {
        return Err(format!("--out is required\n\n{USAGE}").into());
    }
    Ok(args)
}

/// A TorchScript network, or uniform priors and a value of 0.
enum Net {
    Uniform,
    Torch(TorchNet),
}

impl Net {
    fn load(path: Option<&PathBuf>, input: Input, device: tch::Device) -> Result<Net, Error> {
        match path {
            None => Ok(Net::Uniform),
            Some(p) if p.as_os_str() == "uniform" => Ok(Net::Uniform),
            Some(p) => Ok(Net::Torch(TorchNet::load(p, input, device)?)),
        }
    }
}

impl Evaluator for Net {
    fn evaluate(&mut self, positions: &[Position], logits: &mut Vec<f32>, values: &mut Vec<f32>) -> Result<(), Error> {
        match self {
            Net::Uniform => Uniform.evaluate(positions, logits, values),
            Net::Torch(net) => net.evaluate(positions, logits, values),
        }
    }
}

fn play_match(args: &Args, a: &mut Net, b: &mut Net) -> Result<(), Error> {
    let mut m = Match::new(args.size, args.config.clone(), args.parallel, args.games, args.seed);
    while m.step(a, b)? {}
    let r = m.result;
    println!(
        "{{\"games\": {}, \"wins\": {}, \"games_as_white\": {}, \"wins_as_white\": {}}}",
        r.games, r.wins, r.games_as_white, r.wins_as_white
    );
    Ok(())
}

fn self_play(args: &Args, evaluator: &mut Net) -> Result<(), Error> {
    let out = args.out.as_ref().expect("checked in parse_args");
    std::fs::create_dir_all(out)?;
    let mut selfplay =
        SelfPlay::new(args.size, args.config.clone(), args.parallel, args.games, args.seed, args.input == Input::Dual);
    let start = Instant::now();
    let mut chunk = 0;
    let mut games_in_chunk = 0;
    let mut positions = 0;
    let mut write = |selfplay: &mut SelfPlay, games: usize, chunk: &mut usize| -> Result<(), Error> {
        let records = selfplay.take_records();
        if records.is_empty() {
            return Ok(());
        }
        let stem = format!("seed{}-chunk{:05}", args.seed, chunk);
        records.write(out, &stem)?;
        positions += records.len();
        *chunk += 1;
        let secs = start.elapsed().as_secs_f64();
        eprintln!(
            "{games} games, {positions} positions, {:.0} evaluations/s, {:.1} games/s",
            selfplay.evaluations as f64 / secs,
            games as f64 / secs
        );
        Ok(())
    };
    while selfplay.step(evaluator)? {
        if selfplay.games_finished - games_in_chunk >= args.chunk_games {
            games_in_chunk = selfplay.games_finished;
            write(&mut selfplay, games_in_chunk, &mut chunk)?;
        }
    }
    let finished = selfplay.games_finished;
    write(&mut selfplay, finished, &mut chunk)
}

/// libtorch's OpenMP threads spin for a while after each network call, which
/// slows the search threads that run next. On the CPU this cost a third of
/// the speed. OpenMP reads OMP_WAIT_POLICY when it loads, before `main`, so
/// if the variable is unset this restarts the program with it set to PASSIVE.
fn restart_with_passive_openmp() -> Result<(), Error> {
    use std::os::unix::process::CommandExt;
    if std::env::var_os("OMP_WAIT_POLICY").is_some() {
        return Ok(());
    }
    let error = std::process::Command::new(std::env::current_exe()?)
        .args(std::env::args_os().skip(1))
        .env("OMP_WAIT_POLICY", "PASSIVE")
        .exec();
    Err(error.into())
}

fn main() {
    let result = restart_with_passive_openmp().and_then(|()| parse_args()).and_then(|args| {
        let mut net = Net::load(args.model.as_ref(), args.input, args.device)?;
        if args.gtp {
            let mut gtp = Gtp::new(args.size, args.config.clone(), net);
            return gtp.run(std::io::stdin().lock(), std::io::stdout().lock());
        }
        match &args.opponent {
            None => self_play(&args, &mut net),
            Some(path) => {
                let mut opponent = Net::load(Some(path), args.opponent_input, args.device)?;
                play_match(&args, &mut net, &mut opponent)
            }
        }
    });
    if let Err(e) = result {
        eprintln!("hex-selfplay: {e}");
        std::process::exit(1);
    }
}
