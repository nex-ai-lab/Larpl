use super::offsets::EXIT_GAME;

fn wanted(value: Option<&str>) -> bool {
    !value.is_some_and(|v| v.trim() == "0")
}

fn takes(hash: u32) -> bool {
    hash == EXIT_GAME
}

fn received(hash: u32) -> bool {
    dispatch(hash, || crate::modules::lifecycle::end_title("Exit Game in the pause menu", Box::new(|| {})))
}

fn dispatch(hash: u32, end_title: impl FnOnce()) -> bool {
    if !takes(hash) {
        return false;
    }
    tracing::info!(
        "pause menu: Exit Game chosen; ending the title as its window's close button does"
    );
    end_title();
    true
}

pub(super) fn enabled() -> bool {
    wanted(std::env::var("LARP_EXIT_GAME").ok().as_deref())
}

pub(super) fn install() -> Result<(), &'static str> {
    crate::scriptevents::register(received)?;
    tracing::info!(
        "pause menu: Exit Game ends the title (LARP_EXIT_GAME=0 leaves it to the title)"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn larp_exit_game_0_leaves_the_title_alone() {
        assert!(!wanted(Some("0")));
        assert!(!wanted(Some(" 0 ")));
        assert!(wanted(None));
        assert!(wanted(Some("1")));
        assert!(wanted(Some("")));
    }

    #[test]
    fn confirmed_exit_invokes_the_title_shutdown_once() {
        let mut ended = 0;
        assert!(dispatch(EXIT_GAME, || ended += 1));
        assert!(!dispatch(EXIT_GAME ^ 1, || ended += 1));
        assert_eq!(ended, 1);
    }

    #[test]
    fn every_other_event_reaches_the_title() {
        assert!(takes(EXIT_GAME));
        for hash in [
            0,
            1,
            EXIT_GAME - 1,
            EXIT_GAME + 1,
            EXIT_GAME ^ 0x8000_0000,
            u32::MAX,
        ] {
            assert!(!takes(hash), "took {hash:#x}");
            assert!(!received(hash), "received {hash:#x}");
        }
    }
}
