macro_rules! typed_exports {
    ($table:ident, $backend:ident, $safety:literal;
     $($name:ident($($arg:ident: $input:ty),*) -> $ret:ty = $missing:expr;)*) => {
        #[derive(Clone, Copy, Default)]
        #[repr(C)]
        pub struct $table {
            $(pub $name: Option<unsafe extern "system" fn($($input),*) -> $ret>,)*
        }

        impl $table {
            fn complete(&self) -> bool {
                $(self.$name.is_some())&&*
            }
        }

        $(
            #[doc = "# Safety"]
            #[doc = $safety]
            #[unsafe(no_mangle)]
            pub unsafe extern "system" fn $name($($arg: $input),*) -> $ret {
                match $backend.get().and_then(|table| table.$name) {
                    Some(entry) => unsafe { entry($($arg),*) },
                    None => $missing,
                }
            }
        )*

        #[cfg(test)]
        fn test_table() -> $table {
            $table {
                $($name: {
                    unsafe extern "system" fn mock($($arg: $input),*) -> $ret {
                        $(let _ = $arg;)*
                        $missing
                    }
                    Some(mock)
                },)*
            }
        }
    };
}

pub(crate) use typed_exports;
