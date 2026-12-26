use super::*;
use art::SLOTS;
const MAX: u64 = 16 << 20;
const NAME: &str = "LMB Launcher (Larp More Better)";
#[derive(Clone, Debug, PartialEq)]
enum Data {
    Object(Vec<Node>),
    Raw(u8, Vec<u8>),
}
#[derive(Clone, Debug, PartialEq)]
struct Node {
    key: Vec<u8>,
    value: Data,
}
fn take<'a>(s: &mut &'a [u8], n: usize) -> Result<&'a [u8]> {
    let (a, b) = s.split_at_checked(n).context("truncated KV1")?;
    *s = b;
    Ok(a)
}
fn cstr<'a>(s: &mut &'a [u8]) -> Result<&'a [u8]> {
    let n = s.iter().position(|&b| b == 0).context("missing NUL")?;
    Ok(&take(s, n + 1)?[..n])
}
fn object(s: &mut &[u8], depth: u8, count: &mut usize) -> Result<Vec<Node>> {
    ensure!(depth <= 32);
    let mut out = vec![];
    loop {
        let t = take(s, 1)?[0];
        if t == 8 {
            return Ok(out);
        }
        *count += 1;
        ensure!(*count <= 200000);
        let key = cstr(s)?.to_owned();
        let value = match t {
            0 => Data::Object(object(s, depth + 1, count)?),
            1 => Data::Raw(t, cstr(s)?.into()),
            2 | 3 | 4 | 6 | 7 => Data::Raw(t, take(s, if t == 7 { 8 } else { 4 })?.into()),
            _ => bail!("unsupported KV1 type {t}"),
        };
        out.push(Node { key, value })
    }
}
fn write(nodes: &[Node], b: &mut Vec<u8>) {
    for n in nodes {
        b.push(match &n.value {
            Data::Object(_) => 0,
            Data::Raw(t, _) => *t,
        });
        b.extend(&n.key);
        b.push(0);
        match &n.value {
            Data::Object(v) => write(v, b),
            Data::Raw(t, v) => {
                b.extend(v);
                if *t == 1 {
                    b.push(0)
                }
            }
        }
    }
    b.push(8)
}
fn strval(v: &str) -> Data {
    Data::Raw(1, v.as_bytes().into())
}
fn int(n: u32) -> Data {
    Data::Raw(2, n.to_le_bytes().into())
}
fn get<'a>(nodes: &'a [Node], k: &str) -> Result<Option<&'a Data>> {
    let mut matches = nodes
        .iter()
        .filter(|n| n.key.eq_ignore_ascii_case(k.as_bytes()));
    let n = matches.next();
    ensure!(matches.next().is_none(), "ambiguous {k}");
    Ok(n.map(|n| &n.value))
}
fn put(nodes: &mut Vec<Node>, k: &str, v: Data) {
    if let Some(n) = nodes
        .iter_mut()
        .find(|n| n.key.eq_ignore_ascii_case(k.as_bytes()))
    {
        n.value = v
    } else {
        nodes.push(Node {
            key: k.as_bytes().into(),
            value: v,
        })
    }
}
pub struct VdfDoc {
    nodes: Vec<Node>,
}
impl VdfDoc {
    pub fn parse(mut data: &[u8]) -> Result<Self> {
        ensure!(data.len() <= MAX as usize);
        let nodes = object(&mut data, 1, &mut 0)?;
        ensure!(
            data.is_empty() && nodes.len() == 1 && nodes[0].key.eq_ignore_ascii_case(b"shortcuts")
        );
        let Data::Object(entries) = &nodes[0].value else {
            bail!("shortcuts root")
        };
        let mut seen = std::collections::BTreeSet::new();
        for e in entries {
            ensure!(
                matches!(e.value, Data::Object(_))
                    && seen.insert(std::str::from_utf8(&e.key)?.parse::<u32>()?)
            )
        }
        Ok(Self { nodes })
    }
    pub fn encode(&self) -> Vec<u8> {
        let mut v = vec![];
        write(&self.nodes, &mut v);
        v
    }
    fn upsert(&mut self, exe: &Path, grid: &Path, proton: bool) -> Result<u32> {
        ensure!(
            exe.is_absolute()
                && exe
                    .extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(|e| e.eq_ignore_ascii_case("exe"))
        );
        let path = exe.to_str().context("path")?;
        ensure!(!path.contains(['"', '\0', '\n']));
        let quoted = format!("\"{path}\"");
        let start = format!("\"{}\"", exe.parent().unwrap().display());
        let mut id = crc32fast::hash(format!("{quoted}{NAME}").as_bytes()) | 0x80000000;
        let Data::Object(entries) = &mut self.nodes[0].value else {
            unreachable!()
        };
        let mut found = None;
        let mut ids = std::collections::BTreeSet::new();
        let mut keys = std::collections::BTreeSet::new();
        for (index, e) in entries.iter().enumerate() {
            keys.insert(std::str::from_utf8(&e.key)?.parse::<u32>()?);
            let Data::Object(v) = &e.value else {
                unreachable!()
            };
            let app = match get(v, "appid")? {
                Some(Data::Raw(2, b)) => Some(u32::from_le_bytes(b.as_slice().try_into()?)),
                None => None,
                _ => bail!("appid type"),
            };
            if let Some(a) = app {
                ensure!(ids.insert(a), "duplicate Steam id")
            }
            let same = match get(v, "Exe")? {
                Some(Data::Raw(1, b)) => {
                    if cfg!(windows) {
                        b.eq_ignore_ascii_case(quoted.as_bytes())
                    } else {
                        b == quoted.as_bytes()
                    }
                }
                _ => false,
            };
            if same {
                ensure!(found.is_none(), "multiple entries");
                found = Some((index, app))
            } else {
                ensure!(
                    get(v, "AppName")? != Some(&strval(NAME)),
                    "old shortcut requires adoption"
                )
            }
        }
        let nodes = match found {
            Some((idx, a)) => {
                if let Some(a) = a {
                    id = a
                } else {
                    ensure!(!ids.contains(&id))
                }
                let Data::Object(n) = &mut entries[idx].value else {
                    unreachable!()
                };
                n
            }
            None => {
                ensure!(!ids.contains(&id), "appid collision");
                let key = (0u32..).find(|n| !keys.contains(n)).unwrap();
                entries.push(Node {
                    key: key.to_string().into_bytes(),
                    value: Data::Object(vec![]),
                });
                let Data::Object(n) = &mut entries.last_mut().unwrap().value else {
                    unreachable!()
                };
                n
            }
        };
        let switch = if proton {
            "WAYLAND_DISPLAY= %command% --play"
        } else {
            "--play"
        };
        if let Some(old) = get(nodes, "LaunchOptions")? {
            ensure!(
                *old == strval(switch) || *old == strval(""),
                "custom options require review"
            )
        }
        for (k, v) in [
            ("appid", int(id)),
            ("AppName", strval(NAME)),
            ("Exe", strval(&quoted)),
            ("StartDir", strval(&start)),
            ("LaunchOptions", strval(switch)),
            ("AllowOverlay", int(1)),
            ("AllowDesktopConfig", int(1)),
            ("IsHidden", int(0)),
            (
                "icon",
                strval(&grid.join(format!("{id}_icon.png")).to_string_lossy()),
            ),
            ("tags", Data::Object(vec![])),
            ("LastPlayTime", int(0)),
            ("ShortcutPath", strval("")),
        ] {
            if get(nodes, k)?.is_none() || matches!(k, "LaunchOptions" | "StartDir" | "Exe") {
                put(nodes, k, v)
            }
        }
        Ok(id)
    }
}
pub fn accounts(root: &Path) -> Result<Vec<u32>> {
    let p = root.join("userdata");
    clean(&p)?;
    let mut v = vec![];
    for entry in fs::read_dir(p)? {
        let d = entry?;
        if d.file_type()?.is_dir()
            && let Ok(n) = d.file_name().to_string_lossy().parse::<u32>()
        {
            v.push(n)
        }
    }
    v.sort();
    Ok(v)
}
fn client() -> Vec<PathBuf> {
    let mut sys = sysinfo::System::new();
    sys.refresh_processes(sysinfo::ProcessesToUpdate::All, true);
    sys.processes()
        .values()
        .filter(|p| {
            matches!(
                p.name().to_string_lossy().to_lowercase().as_str(),
                "steam" | "steam.exe"
            )
        })
        .map(|p| p.exe().unwrap_or(Path::new("")).to_owned())
        .collect()
}
pub fn graceful_exit(root: &Path, consent: bool) -> Result<()> {
    let running = client();
    if running.is_empty() {
        return Ok(());
    }
    ensure!(consent, "Close Steam and continue");
    let exe = root
        .join(if cfg!(windows) { "steam.exe" } else { "steam" })
        .canonicalize()?;
    ensure!(
        running
            .iter()
            .any(|p| p.canonicalize().ok().as_ref() == Some(&exe))
    );
    std::process::Command::new(exe).arg("-shutdown").spawn()?;
    let start = std::time::Instant::now();
    while !client().is_empty() {
        ensure!(start.elapsed().as_secs() < 30, "Steam still running");
        std::thread::sleep(std::time::Duration::from_millis(500))
    }
    Ok(())
}
pub struct Install<'a> {
    pub steam: &'a Path,
    pub account: u32,
    pub exe: &'a Path,
    pub art: &'a [PathBuf],
    pub proton: bool,
}
pub fn installed(steam: &Path, account: u32, exe: &Path) -> Result<bool> {
    let doc = VdfDoc::parse(&load(
        &steam.join(format!("userdata/{account}/config/shortcuts.vdf")),
    )?)?;
    let quoted = format!("\"{}\"", exe.display());
    if let Data::Object(entries) = &doc.nodes[0].value {
        for e in entries {
            if let Data::Object(v) = &e.value
                && matches!(get(v,"Exe")?,Some(Data::Raw(1,b)) if b.eq_ignore_ascii_case(quoted.as_bytes()))
                && matches!(get(v,"LaunchOptions")?,Some(Data::Raw(1,b)) if b==b"--play")
            {
                return Ok(true);
            }
        }
    }
    Ok(false)
}
pub fn apply(plan: Install<'_>) -> Result<u32> {
    apply_with_consent(plan, false)
}
pub fn apply_with_consent(plan: Install<'_>, consent: bool) -> Result<u32> {
    graceful_exit(plan.steam, consent)?;
    ensure!(accounts(plan.steam)?.contains(&plan.account));
    apply_at(plan, ensure_closed)
}
fn ensure_closed() -> Result<()> {
    ensure!(client().is_empty(), "Steam reopened");
    Ok(())
}
const EMPTY: &[u8] = b"\0shortcuts\0\x08\x08";
fn load(p: &Path) -> Result<Vec<u8>> {
    clean(p)?;
    if p.try_exists()? {
        read(p, MAX)
    } else {
        Ok(EMPTY.into())
    }
}
#[derive(serde::Serialize, serde::Deserialize)]
struct Journal {
    id: u32,
    old: String,
    new: String,
    art: Map<String>,
}
fn recover(p: &Path, grid: &Path, journal: &Path) -> Result<()> {
    clean(journal)?;
    if !journal.try_exists()? {
        return Ok(());
    }
    let j: Journal = parse(&read(journal, 8192)?)?;
    let hash = digest(&load(p)?);
    if hash == j.old {
        for (_, suffix, _, _) in SLOTS {
            let name = format!("{}{suffix}.png", j.id);
            if let Some(h) = j.art.get(&name) {
                let dst = grid.join(name);
                clean(&dst)?;
                if dst.try_exists()? && digest(&read(&dst, 32 << 20)?) == *h {
                    fs::remove_file(dst)?
                }
            }
        }
    } else {
        ensure!(hash == j.new, "Steam changed during recovery")
    }
    fs::remove_file(journal)?;
    Ok(())
}
fn backup(dir: &Path, bytes: &[u8]) -> Result<()> {
    let mut backups = vec![];
    for ent in fs::read_dir(dir)? {
        let f = ent?;
        let name = f.file_name();
        let name = name.to_string_lossy();
        if let Some(ts) = name
            .strip_prefix("shortcuts.vdf.larp-")
            .and_then(|s| s.strip_suffix(".bak"))
            .and_then(|s| s.parse::<u64>().ok())
            && f.file_type()?.is_file()
        {
            backups.push((ts, f.path()))
        }
    }
    backups.sort();
    let ts = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)?
        .as_secs()
        .max(backups.last().map_or(0, |e| e.0.saturating_add(1)));
    let mut temp = tempfile::NamedTempFile::new_in(dir)?;
    temp.write_all(bytes)?;
    temp.as_file().sync_all()?;
    temp.persist_noclobber(dir.join(format!("shortcuts.vdf.larp-{ts}.bak")))?;
    for (_, path) in backups.iter().rev().skip(2) {
        fs::remove_file(path)?
    }
    Ok(())
}
fn apply_at(plan: Install<'_>, guard: impl Fn() -> Result<()>) -> Result<u32> {
    let state = state_dir()?.join("steam").join(plan.account.to_string());
    apply_with_state(plan, guard, &state)
}
fn apply_with_state(
    plan: Install<'_>,
    guard: impl Fn() -> Result<()>,
    state: &Path,
) -> Result<u32> {
    let config = plan
        .steam
        .join("userdata")
        .join(plan.account.to_string())
        .join("config");
    let grid = config.join("grid");
    let p = config.join("shortcuts.vdf");
    let journal = state.join(".launcher-pending.json");
    clean(&grid)?;
    guard()?;
    fs::create_dir_all(&grid)?;
    clean(state)?;
    fs::create_dir_all(state)?;
    let _lock = lock(state, ".launcher.lock")?;
    recover(&p, &grid, &journal)?;
    let b = load(&p)?;
    let mut doc = VdfDoc::parse(&b)?;
    ensure!(doc.encode() == b);
    let id = doc.upsert(plan.exe, &grid, plan.proton)?;
    let next = doc.encode();
    let mut round = VdfDoc::parse(&next)?;
    ensure!(round.upsert(plan.exe, &grid, plan.proton)? == id && round.encode() == next);
    let mut art = Map::new();
    for (name, suffix, w, h) in SLOTS {
        let file = format!("{id}{suffix}.png");
        let dst = grid.join(&file);
        clean(&dst)?;
        if dst.try_exists()? {
            continue;
        }
        let bytes = art::render(plan.art, name, w, h)?;
        ensure!(image::load_from_memory(&bytes)?.width() == w);
        art.insert(file, bytes);
    }
    if b == next && art.is_empty() {
        return Ok(id);
    }
    guard()?;
    ensure!(load(&p)? == b, "external edit");
    if p.try_exists()? && next != b {
        backup(state, &b)?
    }
    let record = Journal {
        id,
        old: digest(&b),
        new: digest(&next),
        art: art.iter().map(|(k, v)| (k.clone(), digest(v))).collect(),
    };
    atomic(&journal, &canonical(&record)?)?;
    let result = (|| -> Result<()> {
        for (name, bytes) in art {
            let dst = grid.join(name);
            let mut tmp = tempfile::NamedTempFile::new_in(&grid)?;
            tmp.write_all(&bytes)?;
            tmp.as_file().sync_all()?;
            tmp.persist_noclobber(dst)?;
        }
        guard()?;
        ensure!(load(&p)? == b);
        if next != b {
            atomic(&p, &next)?
        }
        ensure!(load(&p)? == next);
        atomic(
            &state.join(format!(".launcher-{id}.json")),
            &canonical(&record)?,
        )?;
        Ok(())
    })();
    if result.is_ok() {
        fs::remove_file(&journal)?
    } else {
        recover(&p, &grid, &journal)?
    }
    result?;
    Ok(id)
}
pub fn smoke_install(plan: Install<'_>) -> Result<u32> {
    ensure!(plan.steam.file_name().is_some_and(|n| n == "fake-steam") && plan.account == 42);
    let state = plan.steam.join("test-state");
    apply_with_state(plan, ensure_closed, &state)
}
pub fn fixture(root: &Path) -> Result<u32> {
    ensure!(root.file_name().is_some_and(|s| s == "fake-steam"));
    clean(root)?;
    let exe = root.join("Ärt Pack/larp-launcher.exe");
    let config = root.join("userdata/42/config");
    let p = config.join("shortcuts.vdf");
    clean(&p)?;
    fs::create_dir_all(&config)?;
    let run = || {
        apply_with_state(
            Install {
                steam: root,
                account: 42,
                exe: &exe,
                art: &[],
                proton: false,
            },
            || Ok(()),
            &root.join("test-state"),
        )
    };
    let id = run()?;
    let b = read(&p, MAX)?;
    ensure!(b.windows(7).any(|w| w == b"--play\0"));
    ensure!(run()? == id && read(&p, MAX)? == b);
    for (_, suffix, w, h) in SLOTS {
        let p = config.join(format!("grid/{id}{suffix}.png"));
        ensure!(image::image_dimensions(p)? == (w, h))
    }
    Ok(id)
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn supports_renamed_launcher_exe() {
        let mut d = VdfDoc::parse(EMPTY).unwrap();
        let r = std::env::current_dir().unwrap();
        let exe = r.join("Play the Game.exe");
        let id = d.upsert(&exe, &r, false).unwrap();
        assert!(id & 0x80000000 != 0);
    }
    #[test]
    fn five_slots() {
        let d = tempfile::tempdir().unwrap();
        fixture(&d.path().join("fake-steam")).unwrap();
    }
    #[test]
    fn raw_roundtrip() {
        let mut b = EMPTY[..11].to_vec();
        b.extend_from_slice(b"\x000\0");
        for t in [1, 2, 3, 4, 6, 7] {
            b.extend([t, b'x', 0]);
            b.extend(vec![255; if t == 7 { 8 } else { 4 }]);
            if t == 1 {
                b.push(0)
            }
        }
        b.extend([8, 8, 8]);
        assert_eq!(VdfDoc::parse(&b).unwrap().encode(), b);
        for n in 0..b.len() {
            assert!(VdfDoc::parse(&b[..n]).is_err())
        }
        b[14] = 5;
        assert!(VdfDoc::parse(&b).is_err())
    }
    #[test]
    fn refuse() {
        let t = tempfile::tempdir().unwrap();
        assert!(
            apply_at(
                Install {
                    steam: t.path(),
                    account: 7,
                    exe: t.path(),
                    art: &[],
                    proton: false
                },
                || bail!("Steam running")
            )
            .is_err()
        );
        assert!(!t.path().join("userdata").exists())
    }
    #[test]
    fn id_and_preservation() {
        let mut d = VdfDoc::parse(EMPTY).unwrap();
        let r = std::env::current_dir().unwrap();
        let exe = r.join("Ä A/larp-launcher.exe");
        let id = d.upsert(&exe, &r, false).unwrap();
        assert_eq!(
            id,
            crc32fast::hash(format!("\"{}\"{NAME}", exe.display()).as_bytes()) | 0x80000000
        );
        let Data::Object(v) = &mut d.nodes[0].value else {
            panic!()
        };
        let Data::Object(e) = &mut v[0].value else {
            panic!()
        };
        put(e, "AppName", strval("mine"));
        put(e, "appid", int(42));
        put(e, "unknown", int(33));
        let b = d.encode();
        assert_eq!(d.upsert(&exe, &r, false).unwrap(), 42);
        assert_eq!(b, d.encode())
    }
    #[test]
    fn user_art_and_backup() {
        let d = tempfile::tempdir().unwrap();
        let root = d.path();
        let config = root.join("userdata/42/config");
        let grid = config.join("grid");
        fs::create_dir_all(&grid).unwrap();
        let exe = root.join("larp-launcher.exe");
        let id = VdfDoc::parse(EMPTY)
            .unwrap()
            .upsert(&exe, &grid, false)
            .unwrap();
        let file = grid.join(format!("{id}_icon.png"));
        fs::write(&file, "custom").unwrap();
        let vdf = config.join("shortcuts.vdf");
        fs::write(&vdf, EMPTY).unwrap();
        let plan = || Install {
            steam: root,
            exe: &exe,
            account: 42,
            art: &[],
            proton: false,
        };
        let private = root.join("state");
        fs::write(config.join("shortcuts.vdf.bak"), "mine").unwrap();
        let apply_at =
            |plan, guard: &dyn Fn() -> Result<()>| apply_with_state(plan, guard, &private);
        let mut_count = std::cell::Cell::new(0);
        assert!(
            apply_at(plan(), &|| {
                mut_count.set(mut_count.get() + 1);
                ensure!(mut_count.get() < 3, "Steam reopened");
                Ok(())
            })
            .is_err()
        );
        assert_eq!(fs::read(&vdf).unwrap(), EMPTY);
        assert_eq!(fs::read_dir(&grid).unwrap().count(), 1);
        apply_at(plan(), &|| Ok(())).unwrap();
        assert_eq!(fs::read(config.join("shortcuts.vdf.bak")).unwrap(), b"mine");
        for i in 0..5 {
            backup(&private, &[i]).unwrap()
        }
        assert_eq!(
            fs::read_dir(&private)
                .unwrap()
                .flatten()
                .filter(|e| e.path().extension().is_some_and(|s| s == "bak"))
                .count(),
            3
        );
        let path = grid.join(format!("{id}p.png"));
        fs::remove_file(&path).unwrap();
        mut_count.set(0);
        assert!(
            apply_at(plan(), &|| {
                mut_count.set(mut_count.get() + 1);
                ensure!(mut_count.get() < 3);
                Ok(())
            })
            .is_err()
        );
        assert!(!path.exists());
        assert_eq!(fs::read_dir(&config).unwrap().count(), 3);
        assert_eq!(fs::read(&file).unwrap(), b"custom");
    }
}
