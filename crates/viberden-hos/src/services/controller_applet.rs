//! The controller screen of the console (`AppletId::Controller`), without a screen: it connects what
//! the game asked for, as a player would do there.
//!
//! A game that cannot be played with the controllers it sees opens this screen until it can. The
//! arguments are laid out as in `Vibeden` `applet_controller.h`.

use crate::services::hid::{HidNpadStyle, HidSharedState};

/// `ControllerSupportArgPrivate::mode` of the screen that connects controllers. The other modes
/// show how to wear the strap, update a controller or change its buttons: nothing to change here.
const MODE_CONTROLLER_SUPPORT: u8 = 0;
/// First value that is no mode. Some games send one; the size of the arguments then tells.
const MODE_COUNT: u8 = 4;
/// Sizes of `ControllerSupportArg`, for four and for eight players.
const SUPPORT_ARG_SIZES: [u32; 2] = [0x21C, 0x430];

/// What the game asks for on the controller screen.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ControllerRequest {
    /// `NpadStyleSet` the game can be played with.
    styles: u32,
    min_players: usize,
    max_players: usize,
    single: bool,
}

impl ControllerRequest {
    /// Reads the storages the game pushed: common arguments, private arguments, player arguments.
    fn parse<'a>(mut storages: impl Iterator<Item = &'a [u8]>) -> Option<Self> {
        let _common = storages.next()?;
        let (private, player) = (storages.next()?, storages.next()?);
        let word = |at: usize| {
            let bytes = private.get(at..at.checked_add(4)?)?;
            Some(u32::from_le_bytes(bytes.try_into().ok()?))
        };
        let mode = *private.get(0xA)?;
        let connects = mode == MODE_CONTROLLER_SUPPORT
            || (mode >= MODE_COUNT && SUPPORT_ARG_SIZES.contains(&word(4)?));
        if !connects {
            return None;
        }
        let players = |at: usize| Some(usize::from(*player.get(at)?).clamp(1, 8));
        let single = *player.get(5)? != 0;
        let (min_players, max_players) = if single {
            (1, 1)
        } else {
            (players(0)?, players(1)?)
        };
        Some(Self {
            styles: word(0xC)?,
            min_players,
            max_players,
            single,
        })
    }

    /// The controller player `index` gets when their own cannot be used.
    fn style_for(self, index: usize) -> Option<HidNpadStyle> {
        // Two halves of a pair go to two players, the left one first.
        let halves = if index.is_multiple_of(2) {
            [HidNpadStyle::JoyLeft, HidNpadStyle::JoyRight]
        } else {
            [HidNpadStyle::JoyRight, HidNpadStyle::JoyLeft]
        };
        [HidNpadStyle::Fullkey, HidNpadStyle::JoyDual]
            .into_iter()
            .chain(halves)
            .find(|style| self.styles & style.style_bit() != 0)
    }
}

/// Connects what the game asked for in `storages` and returns `ControllerSupportResultInfo`.
pub(super) fn run<'a>(
    storages: impl Iterator<Item = &'a [u8]>,
    hid: Option<&HidSharedState>,
) -> Vec<u8> {
    let request = ControllerRequest::parse(storages);
    let players = match (request, hid) {
        (Some(request), Some(hid)) => {
            let connected = hid.connect_players(
                |style| request.styles & style.style_bit() != 0,
                |index| request.style_for(index),
                request.min_players,
                request.max_players,
            );
            if request.single {
                connected.into_iter().take(1).collect()
            } else {
                connected
            }
        }
        _ => vec![0],
    };
    let count = u8::try_from(players.len()).unwrap_or(u8::MAX);
    let first = players
        .first()
        .and_then(|&index| u32::try_from(index).ok())
        .unwrap_or(0);
    let mut info = vec![count, 0, 0, 0];
    info.extend_from_slice(&first.to_le_bytes());
    info.extend_from_slice(&0_u32.to_le_bytes()); // Success
    info
}

#[cfg(test)]
mod tests {
    use super::*;

    const PRO: u32 = 0x01;
    const PAIR: u32 = 0x04;
    const HALVES: u32 = 0x18;

    fn ask(
        hid: &HidSharedState,
        mode: u8,
        styles: u32,
        players: (u8, u8),
        single: bool,
    ) -> [u8; 12] {
        let mut private = vec![0_u8; 0x14];
        private[4..8].copy_from_slice(&0x430_u32.to_le_bytes());
        private[0xA] = mode;
        private[0xC..0x10].copy_from_slice(&styles.to_le_bytes());
        let mut player = vec![0_u8; 0x430];
        (player[0], player[1], player[5]) = (players.0, players.1, u8::from(single));
        let storages = [vec![0_u8; 0x20], private, player];
        run(storages.iter().map(Vec::as_slice), Some(hid))
            .try_into()
            .unwrap()
    }

    fn styles(hid: &HidSharedState) -> Vec<HidNpadStyle> {
        let players = hid.connect_players(|_| true, |_| None, 0, 8);
        let config = hid.publication_config();
        players.iter().map(|&p| config.players[p].style).collect()
    }

    #[test]
    fn a_controller_the_game_cannot_use_is_changed_for_one_it_can() {
        use HidNpadStyle::{Fullkey, JoyDual, JoyLeft, JoyRight};
        let result = |count| [count, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];

        let hid = HidSharedState::new();
        assert_eq!(ask(&hid, 0, PRO | PAIR, (1, 4), false), result(1));
        assert_eq!(styles(&hid), [Fullkey]);
        assert_eq!(ask(&hid, 0, PAIR | HALVES, (1, 4), false), result(1));
        assert_eq!(styles(&hid), [JoyDual]);
        // Two players share the halves, and one of them is enough for a game for one.
        assert_eq!(ask(&hid, 0, HALVES, (2, 2), false), result(2));
        assert_eq!(styles(&hid), [JoyLeft, JoyRight]);
        assert_eq!(ask(&hid, 9, PRO, (4, 8), true), result(1));
        assert_eq!(styles(&hid), [Fullkey]);
    }

    #[test]
    fn the_strap_screen_and_arguments_cut_short_change_nothing() {
        let hid = HidSharedState::new();
        let generation = hid.generation();
        let one = [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
        assert_eq!(ask(&hid, 1, PAIR, (1, 4), false), one);
        let short = [vec![0_u8; 0x20], vec![0_u8; 0x14], vec![1_u8; 3]];
        let cut = run(short.iter().map(Vec::as_slice), Some(&hid));
        assert_eq!(cut, one);
        assert_eq!(hid.generation(), generation);
    }
}
