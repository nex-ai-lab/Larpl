#[global_allocator]
static HEAP: mimalloc::MiMalloc = mimalloc::MiMalloc;

#[cfg(not(windows))]
fn main() {
    eprintln!("larp-shader-baker runs on Windows");
    std::process::exit(1);
}

#[cfg(windows)]
fn main() -> anyhow::Result<()> {
    cli::run()
}

#[cfg(windows)]
mod cli {
    use std::path::PathBuf;

    use anyhow::{Context, Result, ensure};
    use clap::{Args, Parser, Subcommand};
    use larp_shader_baker::bake::{BakeOptions, GameFiles, bake};
    use larp_shader_baker::passes::PassSources;
    use larp_shader_baker::profile::{HostKeys, HostOptions, settle};
    use larp_shader_baker::verify::{VerifyOptions, verify};
    use larp_shader_baker::workers::thread_count;

    #[derive(Parser)]
    #[command(name = "larp-shader-baker", version, about = "Builds and verifies the PC Bindless shader pack from your own game files.")]
    struct Cli {
        #[command(subcommand)]
        command: Command,
    }

    #[derive(Args)]
    struct HostArgs {
        #[arg(
            long,
            alias = "gpu-profile",
            default_value = "auto",
            help = "`auto` asks this PC's graphics card; `rtx5090`, `amd-rdna3` or a profile JSON file describe another PC."
        )]
        profile: String,
        #[arg(long, help = "Shader tune table the game is started with.")]
        tune_table: Option<PathBuf>,
        #[arg(long, help = "The game is started with HDR output on.")]
        hdr: bool,
        #[arg(long, help = "The game is started with 16x anisotropic filtering off.")]
        no_aniso16: bool,
        #[arg(
            long = "switch",
            value_name = "NAME=VALUE",
            help = "A LARP_* setting the game is started with; those that do not change shaders are skipped."
        )]
        switches: Vec<String>,
        #[arg(long, help = "Keep the caller's LARP_* settings.")]
        inherit_env: bool,
        #[arg(long, help = "Worker threads (default: every logical core).")]
        threads: Option<usize>,
    }

    #[derive(Args)]
    struct PassArgs {
        #[arg(long, help = "Pass manifest to use in place of the built-in one.")]
        manifest: Option<PathBuf>,
        #[arg(long, alias = "pipelines-bin", help = "Pipeline catalog whose passes are added.")]
        catalog: Option<PathBuf>,
        #[arg(long, requires = "catalog", help = "Use only the catalog's passes.")]
        catalog_only: bool,
        #[arg(long, help = "File of extra shader containers.")]
        shaders_bin: Option<PathBuf>,
    }

    #[derive(Subcommand)]
    enum Command {
        #[command(about = "Translate every listed pass from the game files into a new shader pack.")]
        Bake {
            #[arg(long)]
            rpf: PathBuf,
            #[arg(long)]
            exe: Option<PathBuf>,
            #[arg(long)]
            out: PathBuf,
            #[arg(long, help = "Also write the JSON summary to this file.")]
            summary_out: Option<PathBuf>,
            #[command(flatten)]
            passes: PassArgs,
            #[command(flatten)]
            host: HostArgs,
        },
        #[command(about = "Read every listed pass back through the game's own shader cache reader.")]
        Verify {
            #[arg(long)]
            pack: PathBuf,
            #[arg(long = "sample-rpf", alias = "rpf")]
            rpf: PathBuf,
            #[arg(long)]
            exe: Option<PathBuf>,
            #[arg(long, help = "Look passes up without translating a missing one in its place.")]
            compiler_free: bool,
            #[arg(long, help = "Translate every pass again and compare it with the pack.")]
            retranslate: bool,
            #[command(flatten)]
            passes: PassArgs,
            #[command(flatten)]
            host: HostArgs,
        },
        #[command(about = "Print the shader keys the profile gives.")]
        DumpProfile {
            #[command(flatten)]
            host: HostArgs,
        },
    }

    impl HostArgs {
        fn settle(&self) -> Result<HostKeys> {
            settle(&HostOptions {
                profile: &self.profile,
                tune_table: self.tune_table.as_deref(),
                hdr: self.hdr,
                no_aniso16: self.no_aniso16,
                switches: &self.switches,
                inherit_env: self.inherit_env,
            })
        }
    }

    impl PassArgs {
        fn sources(&self) -> PassSources<'_> {
            PassSources { manifest: self.manifest.as_deref(), catalog: self.catalog.as_deref(), catalog_only: self.catalog_only }
        }
    }

    pub fn run() -> Result<()> {
        match Cli::parse().command {
            Command::Bake { rpf, exe, out, summary_out, passes, host } => {
                let summary = bake(
                    &BakeOptions {
                        files: GameFiles { rpf: &rpf, exe: exe.as_deref(), shaders_bin: passes.shaders_bin.as_deref() },
                        passes: passes.sources(),
                        out: &out,
                        threads: thread_count(host.threads),
                    },
                    host.settle()?,
                )?;
                let json = serde_json::to_string_pretty(&summary)?;
                if let Some(path) = summary_out {
                    std::fs::write(&path, &json).with_context(|| format!("writing {}", path.display()))?;
                }
                println!("{json}");
                ensure!(summary.variants_failed == 0, "{} shader passes did not translate", summary.variants_failed);
                ensure!(summary.dropped_puts == 0 && summary.records.clean(), "the shader pack does not hold every pass");
            }
            Command::Verify { pack, rpf, exe, compiler_free, retranslate, passes, host } => {
                let summary = verify(
                    &VerifyOptions {
                        files: GameFiles { rpf: &rpf, exe: exe.as_deref(), shaders_bin: passes.shaders_bin.as_deref() },
                        passes: passes.sources(),
                        pack: &pack,
                        threads: thread_count(host.threads),
                        compiler_free,
                        retranslate,
                    },
                    host.settle()?,
                )?;
                println!("{}", serde_json::to_string_pretty(&summary)?);
                ensure!(
                    summary.passed,
                    "the shader pack failed verification: {} missing, {} different, records {:?}",
                    summary.misses,
                    summary.different,
                    summary.records
                );
            }
            Command::DumpProfile { host } => println!("{}", serde_json::to_string_pretty(&host.settle()?)?),
        }
        Ok(())
    }
}
