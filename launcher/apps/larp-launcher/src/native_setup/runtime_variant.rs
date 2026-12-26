use super::NativeNames;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RuntimeVariant {
    #[default]
    Generic,
    Znver5,
}

#[cfg(test)]
thread_local! {
    static TEST_HOST: std::cell::Cell<Option<RuntimeVariant>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(crate) fn on_host<T>(host: RuntimeVariant, run: impl FnOnce() -> T) -> T {
    TEST_HOST.set(Some(host));
    let result = run();
    TEST_HOST.set(None);
    result
}

impl RuntimeVariant {
    pub(crate) fn detect() -> Self {
        #[cfg(test)]
        if let Some(host) = TEST_HOST.get() {
            return host;
        }
        #[cfg(target_arch = "x86_64")]
        if crate::cpu_features::CpuFeatures::detect().is_zen5() {
            return Self::Znver5;
        }
        Self::Generic
    }

    pub(super) fn select(self, tools: &Path, generic: &Path) -> (Self, PathBuf) {
        let names = NativeNames::of_tools(tools);
        let optimized = tools.join(names.znver5_runtime);
        if self == Self::Znver5
            && generic == tools.join(names.runtime)
            && generic.is_file()
            && optimized.is_file()
        {
            return (Self::Znver5, optimized);
        }
        (Self::Generic, generic.to_path_buf())
    }

    pub(super) fn name(self) -> &'static str {
        match self {
            Self::Generic => "generic",
            Self::Znver5 => "znver5",
        }
    }
}
