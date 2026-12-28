use anyhow::{Result, bail, ensure};
use pmoe_format::{Archive, pack, verify};
mod bench;
fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let get = |i: usize| -> Result<&str> {
        Ok(args
            .get(i)
            .ok_or_else(|| anyhow::anyhow!("missing argument {i}"))?
            .as_str())
    };
    match get(0)? {
        "compact-ple" => {
            ensure!(args.len() == 4, "compact-ple SHARD2 DESTINATION BITS");
            println!(
                "Verified {} bytes",
                pmoe_format::ple::convert(get(1)?, get(2)?, get(3)?.parse()?)?
            );
        }
        "verify-ple" => pmoe_format::ple::verify(get(1)?)?,
        "metadata" => {
            let model = Archive::open(get(1)?)?;
            for (k, v) in model.meta {
                if (!k.starts_with("tokenizer.") || k.ends_with("_id"))
                    && !matches!(v, pmoe_format::Value::Strings(_))
                {
                    println!("{k} = {v:?}");
                }
            }
        }
        "validate" | "quality" | "record" | "bench" => {
            if get(0)? != "bench"
                && let Some(case) = args.get(5)
            {
                ensure!(
                    matches!(case.as_str(), "code" | "text" | "agent" | "long"),
                    "unknown case"
                );
            }
            bench::run(&args, get(0)? != "bench")?;
        }
        "inspect" => {
            let m = Archive::open(get(1)?)?;
            println!(
                "{} tensors={} packed={} bytes={}",
                m.text("general.architecture").unwrap_or("continuation"),
                m.tensors.len(),
                m.packed,
                m.data_end
            );
            for (name, t) in &m.tensors {
                println!(
                    "{name} {:?} {:?} offset={} stride={}",
                    t.kind, t.dims, t.offset, t.stride
                );
            }
        }
        "pack" => {
            ensure!(args.len() == 3, "pack SHARD1 OUTPUT");
            let n = pack(get(1)?, get(2)?)?;
            println!("packed and verified {n} bytes");
        }
        "verify" => {
            let m = verify(get(1)?)?;
            println!("verified {} tensors", m.tensors.len())
        }
        "compare" => {
            ensure!(args.len() == 3, "compare SHARD1 PACKED");
            println!("matched {} bytes", pmoe_format::compare(get(1)?, get(2)?)?);
        }
        "retire-source" => {
            ensure!(
                args.len() == 4 && get(3)? == "--remove-verified-first-shard",
                "retire-source SHARD1 PACKED --remove-verified-first-shard"
            );
            let path = std::path::Path::new(get(1)?);
            let md = path.symlink_metadata()?;
            ensure!(
                md.is_file() && path.extension().is_some_and(|ext| ext == "gguf"),
                "expected a regular .gguf file"
            );
            pmoe_format::compare(path, get(2)?)?;
            let now = path.symlink_metadata()?;
            ensure!(
                now.is_file() && md.len() == now.len() && md.modified()? == now.modified()?,
                "source changed during verification"
            );
            std::fs::remove_file(path)?;
        }
        _ => bail!(
            "expected inspect, pack, compact-ple, verify-ple, verify, compare, retire-source, validate, quality, record or bench"
        ),
    }
    Ok(())
}
