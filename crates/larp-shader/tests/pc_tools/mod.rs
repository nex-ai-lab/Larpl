use std::path::PathBuf;

pub fn on_path(tool: &str) -> Option<PathBuf> {
    std::env::split_paths(&std::env::var_os("PATH")?).map(|dir| dir.join(tool)).find(|file| file.is_file())
}

pub fn corpus_file(name: &str) -> Option<Vec<u8>> {
    std::fs::read(PathBuf::from(std::env::var_os("LARP_CORPUS_DXBC_DIR")?).join(name)).ok()
}

#[derive(Debug, Default, PartialEq, Eq)]
pub struct CbvReads {
    pub bytes: Option<u32>,
    pub rows: Vec<u32>,
    pub computed_rows: usize,
    pub fields: std::collections::BTreeSet<(u32, u32)>,
}

pub fn cbv_reads(asm: &str, register: u32) -> CbvReads {
    let mut reads = CbvReads::default();
    let mut handles = std::collections::BTreeSet::new();
    let mut loads = std::collections::BTreeMap::new();
    let bound = format!("%dx.types.ResBind {{ i32 {register}, i32 {register}, i32 0, i8 2 }}");
    let after = |line: &str, start: &str| -> Option<String> {
        let rest = line.split_once(start)?.1;
        Some(rest[..rest.find([',', ')', ' ']).unwrap_or(rest.len())].to_owned())
    };
    for line in asm.lines() {
        let Some((name, value)) = line.split(';').next().unwrap().trim().split_once(" = ") else { continue };
        let handle = value.split_once('(').and_then(|(_, arguments)| after(arguments, "%dx.types.Handle "));
        if value.contains("@dx.op.createHandleFromBinding(") && value.contains(&bound) {
            handles.insert(name.to_owned());
        } else if value.contains("@dx.op.annotateHandle(") && handle.as_ref().is_some_and(|handle| handles.contains(handle)) {
            handles.insert(name.to_owned());
            reads.bytes = after(value, "%dx.types.ResourceProperties { i32 13, i32 ").and_then(|bytes| bytes.parse().ok());
        } else if value.contains("@dx.op.cbufferLoadLegacy.") && handle.is_some_and(|handle| handles.contains(&handle)) {
            let at = value.trim_end_matches(')').rsplit(' ').next().unwrap();
            match at.parse::<u32>() {
                Ok(row) => {
                    reads.rows.push(row);
                    loads.insert(name.to_owned(), row);
                }
                Err(_) => reads.computed_rows += 1,
            }
        } else if value.starts_with("extractvalue %dx.types.CBufRet.")
            && let Some((load, field)) = value.rsplit(' ').next().zip(value.split(' ').nth(2))
                .map(|(field, load)| (load.trim_end_matches(','), field))
            && let Some(&row) = loads.get(load)
        {
            reads.fields.insert((row, field.parse().unwrap()));
        }
    }
    reads
}
