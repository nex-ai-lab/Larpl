pub(crate) fn assert_in_flag_child(test: &str, env: &[(&str, &str)], check: impl FnOnce()) {
    const CHILD: &str = "LARP_TEST_FLAG_CHILD";
    let case = format!("{env:?}");
    if let Ok(running) = std::env::var(CHILD) {
        if running == case {
            check();
        }
        return;
    }
    let name = test.split_once("::").expect("crate-qualified test path").1;
    let mut child = std::process::Command::new(std::env::current_exe().unwrap());
    child.args(["--exact", name, "--test-threads=1"]);
    for (var, _) in std::env::vars_os() {
        if var.to_str().is_some_and(|n| n.starts_with("LARP_")) {
            child.env_remove(var);
        }
    }
    let output = child.env(CHILD, &case).envs(env.iter().copied()).output().unwrap();
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        output.status.success() && stdout.contains("1 passed"),
        "{name} {case}: {stdout} {}",
        String::from_utf8_lossy(&output.stderr)
    );
}
