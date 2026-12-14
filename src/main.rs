//! Plays self-play games with a TorchScript network and writes the samples.

use std::path::PathBuf;
use std::time::Instant;

use hex_selfplay::mcts::{Config, Error, Evaluator, SelfPlay, Uniform};
use hex_selfplay::net::{Input, TorchNet};

const USAGE: &str = "\
Usage: hex-selfplay --out DIR [options]

Plays self-play games and writes training samples to DIR as .npy chunks.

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
  --seed N              random seed (default 0)
";

struct Args {
    out: PathBuf,
    model: Option<PathBuf>,
    input: Input,
    device: tch::Device,
    size: usize,
    games: usize,
    parallel: usize,
    chunk_games: usize,
    seed: u64,
    config: Config,
}

fn parse_args() -> Result<Args, Error> {
    let raw: Vec<String> = std::env::args().skip(1).collect();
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
    };
    let input = match take("input").as_deref() {
        None | Some("grid") => Input::Grid,
        Some("graph") => Input::Graph,
        Some("dual") => Input::Dual,
        Some(other) => return Err(format!("--input must be grid, graph or dual, not {other:?}").into()),
    };
    let device = match take("device").as_deref() {
        None => tch::Device::cuda_if_available(),
        Some("cpu") => tch::Device::Cpu,
        Some("cuda") => tch::Device::Cuda(0),
        Some(other) => return Err(format!("--device must be cpu or cuda, not {other:?}").into()),
    };
    let args = Args {
        out: take("out").map(PathBuf::from).ok_or(format!("--out is required\n\n{USAGE}"))?,
        model: take("model").map(PathBuf::from),
        input,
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
    Ok(args)
}

fn run(args: Args, evaluator: &mut impl Evaluator) -> Result<(), Error> {
    std::fs::create_dir_all(&args.out)?;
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
        records.write(&args.out, &stem)?;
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
    let result = restart_with_passive_openmp().and_then(|()| parse_args()).and_then(|args| match &args.model {
        None => run(args, &mut Uniform),
        Some(path) => {
            let mut net = TorchNet::load(path, args.input, args.device)?;
            run(args, &mut net)
        }
    });
    if let Err(e) = result {
        eprintln!("hex-selfplay: {e}");
        std::process::exit(1);
    }
}
