//! Horizon OS `mii:u`, `mii:e`, and `miiimg` deterministic Mii database services (`#![forbid(unsafe_code)]`).
//!
//! Reference: `Vibeden/src/core/hle/service/mii/` (`mii.cpp`, `mii_result.h`, `types/*.h`).
//! Implements:
//! - `mii:u` / `mii:e` ([`MiiStaticService`] -> [`MiiDatabaseService`]) with a deterministic
//!   in-memory Mii database per session ([`MiiState`]).
//! - `miiimg` ([`MiiImageDatabaseService`]).

use std::sync::{Arc, Mutex};

use crate::ipc::{
    IpcContext, IpcRequest, IpcResponse, OutObject, ServiceCmdMeta, ServiceCmdStatus,
    ServiceHandler,
};
use crate::result::ResultCode;
use crate::services::mii_tables as tables;

const ERROR_MODULE_MII: u32 = 126;

const fn mii_err(desc: u32) -> ResultCode {
    ResultCode::from_raw((desc << 9) | ERROR_MODULE_MII)
}

/// Horizon OS `mii` result code: invalid argument (`module = 126, desc = 1`).
pub const MII_INVALID_ARGUMENT: ResultCode = mii_err(1);
/// Horizon OS `mii` result code: the buffer cannot hold the list (`module = 126, desc = 2`).
pub const MII_INVALID_ARGUMENT_SIZE: ResultCode = mii_err(2);
/// Horizon OS `mii` result code: not found (`module = 126, desc = 4`).
pub const MII_NOT_FOUND: ResultCode = mii_err(4);
/// Horizon OS `mii` result code: database full (`module = 126, desc = 5`).
pub const MII_DATABASE_FULL: ResultCode = mii_err(5);
/// Horizon OS `mii` result code: permission denied (`module = 126, desc = 203`).
pub const MII_PERMISSION_DENIED: ResultCode = mii_err(203);
/// Horizon OS `mii` result code: test mode only (`module = 126, desc = 204`).
pub const MII_TEST_MODE_ONLY: ResultCode = mii_err(204);

/// Exact ABI byte size of `nn::mii::detail::CharInfoRaw` (`0x58`).
pub const CHAR_INFO_SIZE: usize = 0x58;
/// Exact ABI byte size of `CharInfoElement` (`CharInfo` + `Source`, `0x5C`).
pub const CHAR_INFO_ELEMENT_SIZE: usize = 0x5C;
/// Exact ABI byte size of `CoreData` (`0x30`).
pub const CORE_DATA_SIZE: usize = 0x30;
/// Exact ABI byte size of `StoreData` (`0x44`).
pub const STORE_DATA_SIZE: usize = 0x44;
/// Exact ABI byte size of `StoreDataElement` (`StoreData` + `Source`, `0x48`).
pub const STORE_DATA_ELEMENT_SIZE: usize = 0x48;
/// Exact ABI byte size of `Ver3StoreData` (`0x60`).
pub const VER3_STORE_DATA_SIZE: usize = 0x60;
/// `SourceFlag` bits: the Miis of the database and the built-in ones.
const SOURCE_FLAG_DATABASE: u32 = 1 << 0;
const SOURCE_FLAG_DEFAULT: u32 = 1 << 1;
/// `Source` of a listed Mii.
const SOURCE_DATABASE: u32 = 0;
const SOURCE_DEFAULT: u32 = 1;
/// Number of built-in default Miis (`0..=5`).
pub const DEFAULT_MII_COUNT: usize = 6;
/// Maximum entries in the in-memory Mii database.
pub const MAX_MII_DATABASE_ENTRIES: usize = 100;

/// Static command table for `mii:u` / `mii:e` (`nn::mii::detail::IStaticService`).
pub const MII_STATIC_COMMANDS: &[ServiceCmdMeta] = &[ServiceCmdMeta {
    cmd_id: 0,
    name: "GetDatabaseService",
    status: ServiceCmdStatus::Implemented,
}];

/// Static command table for `nn::mii::detail::IDatabaseService`.
pub const MII_DATABASE_COMMANDS: &[ServiceCmdMeta] = &[
    ServiceCmdMeta {
        cmd_id: 0,
        name: "IsUpdated",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 1,
        name: "IsFullDatabase",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 2,
        name: "GetCount",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 3,
        name: "Get",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 4,
        name: "Get1",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 5,
        name: "UpdateLatest",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 6,
        name: "BuildRandom",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 7,
        name: "BuildDefault",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 8,
        name: "Get2",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 9,
        name: "Get3",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 10,
        name: "UpdateLatest1",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 11,
        name: "FindIndex",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 12,
        name: "Move",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 13,
        name: "AddOrReplace",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 14,
        name: "Delete",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 15,
        name: "DestroyFile",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 16,
        name: "DeleteFile",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 17,
        name: "Format",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 18,
        name: "Import",
        status: ServiceCmdStatus::Unimplemented,
    },
    ServiceCmdMeta {
        cmd_id: 19,
        name: "Export",
        status: ServiceCmdStatus::Unimplemented,
    },
    ServiceCmdMeta {
        cmd_id: 20,
        name: "IsBrokenDatabaseWithClearFlag",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 21,
        name: "GetIndex",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 22,
        name: "SetInterfaceVersion",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 23,
        name: "Convert",
        status: ServiceCmdStatus::StubOk,
    },
    ServiceCmdMeta {
        cmd_id: 24,
        name: "ConvertCoreDataToCharInfo",
        status: ServiceCmdStatus::StubOk,
    },
    ServiceCmdMeta {
        cmd_id: 25,
        name: "ConvertCharInfoToCoreData",
        status: ServiceCmdStatus::StubOk,
    },
    ServiceCmdMeta {
        cmd_id: 26,
        name: "Append",
        status: ServiceCmdStatus::Implemented,
    },
];

/// Static command table for `miiimg` (`IImageDatabaseService`).
pub const MII_IMAGE_DATABASE_COMMANDS: &[ServiceCmdMeta] = &[
    ServiceCmdMeta {
        cmd_id: 0,
        name: "Initialize",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 10,
        name: "Reload",
        status: ServiceCmdStatus::Unimplemented,
    },
    ServiceCmdMeta {
        cmd_id: 11,
        name: "GetCount",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 12,
        name: "IsEmpty",
        status: ServiceCmdStatus::Unimplemented,
    },
    ServiceCmdMeta {
        cmd_id: 13,
        name: "IsFull",
        status: ServiceCmdStatus::Unimplemented,
    },
    ServiceCmdMeta {
        cmd_id: 14,
        name: "GetAttribute",
        status: ServiceCmdStatus::Unimplemented,
    },
    ServiceCmdMeta {
        cmd_id: 15,
        name: "LoadImage",
        status: ServiceCmdStatus::Unimplemented,
    },
    ServiceCmdMeta {
        cmd_id: 16,
        name: "AddOrUpdateImage",
        status: ServiceCmdStatus::Unimplemented,
    },
    ServiceCmdMeta {
        cmd_id: 17,
        name: "DeleteImages",
        status: ServiceCmdStatus::Unimplemented,
    },
    ServiceCmdMeta {
        cmd_id: 100,
        name: "DeleteFile",
        status: ServiceCmdStatus::Unimplemented,
    },
    ServiceCmdMeta {
        cmd_id: 101,
        name: "DestroyFile",
        status: ServiceCmdStatus::Unimplemented,
    },
    ServiceCmdMeta {
        cmd_id: 102,
        name: "ImportFile",
        status: ServiceCmdStatus::Unimplemented,
    },
    ServiceCmdMeta {
        cmd_id: 103,
        name: "ExportFile",
        status: ServiceCmdStatus::Unimplemented,
    },
    ServiceCmdMeta {
        cmd_id: 104,
        name: "ForceInitialize",
        status: ServiceCmdStatus::Unimplemented,
    },
];

fn copy_slice_into(dst: &mut [u8], dst_off: usize, src: &[u8]) {
    let Some(end) = dst_off.checked_add(src.len()) else {
        return;
    };
    if let Some(slot) = dst.get_mut(dst_off..end) {
        slot.copy_from_slice(src);
    }
}

fn read_u32_le(slice: &[u8], off: usize) -> Option<u32> {
    let end = off.checked_add(4)?;
    let bytes = slice.get(off..end)?;
    Some(u32::from_le_bytes([
        *bytes.first()?,
        *bytes.get(1)?,
        *bytes.get(2)?,
        *bytes.get(3)?,
    ]))
}

fn read_i32_le(slice: &[u8], off: usize) -> Option<i32> {
    read_u32_le(slice, off).map(u32::cast_signed)
}

fn read_uuid(slice: &[u8], off: usize) -> Option<[u8; 16]> {
    let end = off.checked_add(16)?;
    let bytes = slice.get(off..end)?;
    let mut id = [0_u8; 16];
    id.copy_from_slice(bytes);
    Some(id)
}

/// Deterministic in-memory Mii record (`CharInfo` + `StoreData`).
#[derive(Debug, Clone, PartialEq, Eq, viberden_state::SaveState)]
pub struct MiiRecord {
    /// `0x10`-byte Mii `create_id` UUID (bytes `[0..16)` of `CharInfo`).
    pub create_id: [u8; 16],
    /// Raw `0x58`-byte `CharInfo` wire payload.
    pub char_info: [u8; CHAR_INFO_SIZE],
    /// Raw `0x44`-byte `StoreData` wire payload.
    pub store_data: [u8; STORE_DATA_SIZE],
}

impl MiiRecord {
    fn from_char_info(char_info: [u8; CHAR_INFO_SIZE]) -> Self {
        let create_id = read_uuid(&char_info, 0).unwrap_or([0_u8; 16]);
        let mut store_data = [0_u8; STORE_DATA_SIZE];
        copy_slice_into(&mut store_data, CORE_DATA_SIZE, &create_id);
        Self {
            create_id,
            char_info,
            store_data,
        }
    }

    fn from_store_data(store_data: [u8; STORE_DATA_SIZE]) -> Self {
        let create_id = read_uuid(&store_data, CORE_DATA_SIZE).unwrap_or([0_u8; 16]);
        let mut char_info = [0_u8; CHAR_INFO_SIZE];
        copy_slice_into(&mut char_info, 0, &create_id);
        Self {
            create_id,
            char_info,
            store_data,
        }
    }
}

/// Deterministic per-session Mii database state.
#[derive(Debug, viberden_state::SaveState)]
pub struct MiiState {
    entries: Vec<MiiRecord>,
    update_counter: u64,
    random_seq: u64,
    interface_version: u32,
    image_count: u32,
}

impl Default for MiiState {
    fn default() -> Self {
        Self::new()
    }
}

impl MiiState {
    /// Creates a new [`MiiState`] with an empty database, as on a console where no Mii was made.
    /// The built-in Miis are not part of it: they are listed under their own source.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            entries: Vec::new(),
            update_counter: 0,
            random_seq: 1,
            interface_version: 1,
            image_count: 0,
        }
    }

    /// Returns the number of stored Mii records.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` if no Mii records are stored.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Returns the monotonic database update counter.
    #[must_use]
    pub const fn update_counter(&self) -> u64 {
        self.update_counter
    }

    /// Returns the last configured interface version.
    #[must_use]
    pub const fn interface_version(&self) -> u32 {
        self.interface_version
    }

    /// Lists the Miis of the sources in `source_flag`, the built-in ones last, with their source.
    fn list(&self, source_flag: u32) -> Vec<(MiiRecord, u32)> {
        let mut out = Vec::new();
        if (source_flag & SOURCE_FLAG_DATABASE) != 0 {
            out.extend(
                self.entries
                    .iter()
                    .map(|rec| (rec.clone(), SOURCE_DATABASE)),
            );
        }
        if (source_flag & SOURCE_FLAG_DEFAULT) != 0 {
            out.extend((0_u32..).take(DEFAULT_MII_COUNT).map(|index| {
                let char_info = build_default_char_info(index);
                (MiiRecord::from_char_info(char_info), SOURCE_DEFAULT)
            }));
        }
        out
    }

    fn next_random_char_info(&mut self, age: u32, gender: u32, race: u32) -> [u8; CHAR_INFO_SIZE] {
        let seq = self.random_seq;
        self.random_seq = self.random_seq.wrapping_add(1);
        // One draw apart, or the sequences of two Miis would be the same one shifted.
        let seed = Draw(seq).next();
        build_random_char_info(&mut Draw(seed), age, gender, race)
    }
}

/// Repeatable `SplitMix64` draws, so that a session makes the same Miis when it is replayed.
struct Draw(u64);

impl Draw {
    const fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// A number from 0 to `count - 1`, or 0 when there is nothing to choose from.
    fn below(&mut self, count: u8) -> u8 {
        self.next()
            .checked_rem(u64::from(count))
            .and_then(|value| u8::try_from(value).ok())
            .unwrap_or(0)
    }

    fn one_of(&mut self, values: &[u8]) -> u8 {
        let index = self.below(u8::try_from(values.len()).unwrap_or(u8::MAX));
        values.get(usize::from(index)).copied().unwrap_or(0)
    }

    /// Random (version 4) UUID. The console refuses a Mii whose `create_id` is anything else.
    fn create_id(&mut self) -> [u8; 16] {
        let mut id = ((u128::from(self.next()) << 64) | u128::from(self.next())).to_le_bytes();
        if let Some(version) = id.get_mut(6) {
            *version = 0x40 | (*version & 0x0F);
        }
        if let Some(variant) = id.get_mut(8) {
            *variant = 0x80 | (*variant & 0x3F);
        }
        id
    }
}

/// `CharInfo` of a Mii with the console's default nickname. `looks` goes from `font_region` (0x26)
/// to `mole_y` (0x56).
fn char_info(create_id: [u8; 16], looks: [u8; 49]) -> [u8; CHAR_INFO_SIZE] {
    let mut out = [0_u8; CHAR_INFO_SIZE];
    copy_slice_into(&mut out, 0, &create_id);
    for (i, unit) in "no name".encode_utf16().enumerate() {
        let at = 0x10_usize.saturating_add(i.saturating_mul(2));
        copy_slice_into(&mut out, at, &unit.to_le_bytes());
    }
    copy_slice_into(&mut out, 0x26, &looks);
    out
}

/// Built-in Mii `index`. Its `create_id` is always the same one, so a game that keeps it finds the
/// Mii again.
fn build_default_char_info(index: u32) -> [u8; CHAR_INFO_SIZE] {
    let looks = usize::try_from(index)
        .ok()
        .and_then(|index| tables::BUILT_IN.get(index))
        .copied()
        .unwrap_or([0; 49]);
    let create_id = Draw(0x4D69_6900_0000_0000 | u64::from(index)).create_id();
    char_info(create_id, looks)
}

/// Mii of `CoreData::BuildRandom` (`Vibeden/src/core/hle/service/mii/types/core_data.cpp`): what is
/// drawn, from which table, and the fixed sizes and places. `age` and `race` 3, and `gender` 2,
/// mean any.
fn build_random_char_info(
    draw: &mut Draw,
    age: u32,
    gender: u32,
    race: u32,
) -> [u8; CHAR_INFO_SIZE] {
    const FEMALE: u8 = 1;
    const YOUNG: u8 = 0;
    const ASIAN: u8 = 2;
    let given = |value: u32, any: u32| u8::try_from(value).ok().filter(|_| value < any);
    let mut mostly_middle = |low, middle, high| match draw.below(10) {
        8.. => high,
        4.. => middle,
        _ => low,
    };
    let age = given(age, 3).unwrap_or_else(|| mostly_middle(YOUNG, 1, 2));
    let race = given(race, 3).unwrap_or_else(|| mostly_middle(ASIAN, 1, 0));
    let gender = given(gender, 2).unwrap_or_else(|| draw.below(2));
    let female = gender == FEMALE;
    let group = [gender.wrapping_mul(9), age.wrapping_mul(3), race]
        .into_iter()
        .fold(0_u8, u8::wrapping_add);
    let row = |table: &[&'static [u8]], index: u8| -> &'static [u8] {
        table.get(usize::from(index)).copied().unwrap_or(&[])
    };
    let at_rest = |table: &[u8], kind: u8| table.get(usize::from(kind)).copied().unwrap_or(0);

    let lower = if female && age == YOUNG {
        draw.below(3)
    } else {
        0
    };
    let y = |place: u8| place.saturating_add(lower);
    let hair_color = draw.one_of(row(
        &tables::HAIR_COLOR,
        race.wrapping_mul(3).wrapping_add(age),
    ));
    let eye = draw.one_of(row(&tables::EYE, group));
    let eyebrow = draw.one_of(row(&tables::EYEBROW, group));
    // The turn is stored against the type's own turn at rest, so every type looks as straight.
    let eye_turn = if female { 3 } else { 4 };
    let eye_model = if female { 4 } else { 2 };
    let eye_rotate = at_rest(&tables::EYE_ROTATE, eye)
        .saturating_add(eye_turn)
        .saturating_sub(at_rest(&tables::EYE_ROTATE, eye_model));
    let eyebrow_model = if race == ASIAN { 6 } else { 0 };
    let eyebrow_rotate = at_rest(&tables::EYEBROW_ROTATE, eyebrow)
        .saturating_add(6)
        .saturating_sub(at_rest(&tables::EYEBROW_ROTATE, eyebrow_model));
    let has_hair_on_face = !female && age != YOUNG && draw.below(10) < 2;
    let which = if has_hair_on_face { draw.below(4) } else { 0 };
    let mut face_hair = |bit: u8| {
        if which & bit == 0 {
            0
        } else {
            draw.below(5).saturating_add(1)
        }
    };
    let beard = face_hair(1);
    let mustache = face_hair(2);
    let worn = draw.below(100);
    let glasses = row(&tables::GLASSES, age)
        .iter()
        .position(|below| worn < *below)
        .and_then(|kind| u8::try_from(kind).ok())
        .unwrap_or(0);

    let looks = [
        0,              // font_region
        draw.below(12), // favorite_color
        gender,
        64, // height
        64, // build
        0,  // type
        0,  // region_move
        draw.one_of(row(&tables::FACELINE, group)),
        draw.one_of(row(
            &tables::FACELINE_COLOR,
            gender.wrapping_mul(3).wrapping_add(race),
        )),
        draw.one_of(row(&tables::FACELINE_WRINKLE, group)),
        draw.one_of(row(&tables::FACELINE_MAKEUP, group)),
        draw.one_of(row(&tables::HAIR, group)),
        hair_color,
        draw.below(2), // hair_flip
        eye,
        draw.one_of(row(&tables::EYE_COLOR, race)),
        4, // eye_scale
        3, // eye_aspect
        eye_rotate,
        2, // eye_x
        y(12),
        eyebrow,
        hair_color,
        4, // eyebrow_scale
        3, // eyebrow_aspect
        eyebrow_rotate,
        2, // eyebrow_x
        y(if race == ASIAN { 9 } else { 10 }),
        draw.one_of(row(&tables::NOSE, group)),
        if female { 3 } else { 4 }, // nose_scale
        y(9),
        draw.one_of(row(&tables::MOUTH, group)),
        if female {
            draw.one_of(&tables::MOUTH_COLOR)
        } else {
            tables::MOUTH_COLOR[0]
        },
        4, // mouth_scale
        3, // mouth_aspect
        y(13),
        hair_color, // beard_color
        beard,
        mustache,
        4, // mustache_scale
        y(10),
        glasses,
        8, // glass_color
        4, // glass_scale
        y(10),
        0,  // mole_type
        4,  // mole_scale
        2,  // mole_x
        20, // mole_y
    ];
    char_info(draw.create_id(), looks)
}

/// Horizon OS `mii:u` / `mii:e` root static service (`nn::mii::detail::IStaticService`).
#[derive(Debug, viberden_state::SaveState)]
pub struct MiiStaticService {
    service_name: &'static str,
    is_system: bool,
    state: Arc<Mutex<MiiState>>,
}

impl Default for MiiStaticService {
    fn default() -> Self {
        Self::new_user()
    }
}

impl MiiStaticService {
    /// Creates a `mii:u` (non-system) static service with fresh deterministic state.
    #[must_use]
    pub fn new_user() -> Self {
        Self::with_state("mii:u", false, Arc::new(Mutex::new(MiiState::new())))
    }

    /// Creates a `mii:e` (system) static service with fresh deterministic state.
    #[must_use]
    pub fn new_system() -> Self {
        Self::with_state("mii:e", true, Arc::new(Mutex::new(MiiState::new())))
    }

    /// Creates a `mii:u` or `mii:e` static service sharing `state`.
    #[must_use]
    pub const fn with_state(
        service_name: &'static str,
        is_system: bool,
        state: Arc<Mutex<MiiState>>,
    ) -> Self {
        Self {
            service_name,
            is_system,
            state,
        }
    }
}

impl ServiceHandler for MiiStaticService {
    crate::ipc::saved_service!(MiiStaticService);

    fn service_name(&self) -> &'static str {
        self.service_name
    }

    fn interface_name(&self) -> &'static str {
        "nn::mii::detail::IStaticService"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        MII_STATIC_COMMANDS
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        if req.cmd_id == 0 {
            IpcResponse {
                result: ResultCode::SUCCESS,
                raw_out: Vec::new(),
                out_buffers_b: Vec::new(),
                out_buffers_c: Vec::new(),
                out_objects: vec![OutObject::Interface(Box::new(MiiDatabaseService::new(
                    self.service_name,
                    self.is_system,
                    Arc::clone(&self.state),
                )))],
                always_move_handles: false,
            }
        } else {
            ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
            IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
        }
    }
}

/// Horizon OS `nn::mii::detail::IDatabaseService` sub-interface.
#[derive(Debug, viberden_state::SaveState)]
pub struct MiiDatabaseService {
    service_name: &'static str,
    is_system: bool,
    state: Arc<Mutex<MiiState>>,
    last_seen_update: u64,
}

impl MiiDatabaseService {
    /// Creates an `IDatabaseService` bound to `state`.
    #[must_use]
    pub const fn new(
        service_name: &'static str,
        is_system: bool,
        state: Arc<Mutex<MiiState>>,
    ) -> Self {
        Self {
            service_name,
            is_system,
            state,
            last_seen_update: 0,
        }
    }

    fn handle_is_updated(&mut self, req: &IpcRequest<'_>) -> IpcResponse {
        if req.raw_in.len() < 4 {
            return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
        }
        let Ok(guard) = self.state.lock() else {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
        };
        let updated = guard.update_counter != self.last_seen_update;
        self.last_seen_update = guard.update_counter;
        IpcResponse::ok_raw(vec![u8::from(updated)])
    }

    fn handle_get_count(&self, req: &IpcRequest<'_>) -> IpcResponse {
        let Some(source_flag) = read_u32_le(req.raw_in, 0) else {
            return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
        };
        let Ok(guard) = self.state.lock() else {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
        };
        let count = u32::try_from(guard.list(source_flag).len()).unwrap_or(u32::MAX);
        IpcResponse::ok_raw(count.to_le_bytes().to_vec())
    }

    fn handle_get_list(
        &self,
        req: &IpcRequest<'_>,
        elem_size: usize,
        is_store: bool,
        has_source: bool,
    ) -> IpcResponse {
        let Some(source_flag) = read_u32_le(req.raw_in, 0) else {
            return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
        };
        let cap_bytes = req.buffer_b_lens.first().copied().unwrap_or(0);
        let max_elems = cap_bytes.checked_div(elem_size).unwrap_or(0);
        let Ok(guard) = self.state.lock() else {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
        };
        let listed = guard.list(source_flag);
        drop(guard);
        let count = listed.len();
        if count > max_elems {
            return IpcResponse::err(MII_INVALID_ARGUMENT_SIZE);
        }
        let buf_len = count.saturating_mul(elem_size);
        let mut out_buf = vec![0_u8; buf_len];
        for (i, (rec, source)) in listed.iter().enumerate() {
            let off = i.saturating_mul(elem_size);
            if is_store {
                copy_slice_into(&mut out_buf, off, &rec.store_data);
                if has_source {
                    copy_slice_into(
                        &mut out_buf,
                        off.saturating_add(STORE_DATA_SIZE),
                        &source.to_le_bytes(),
                    );
                }
            } else {
                copy_slice_into(&mut out_buf, off, &rec.char_info);
                if has_source {
                    copy_slice_into(
                        &mut out_buf,
                        off.saturating_add(CHAR_INFO_SIZE),
                        &source.to_le_bytes(),
                    );
                }
            }
        }
        let count_u32 = u32::try_from(count).unwrap_or(u32::MAX);
        IpcResponse {
            result: ResultCode::SUCCESS,
            raw_out: count_u32.to_le_bytes().to_vec(),
            out_buffers_b: if req.buffer_b_lens.is_empty() {
                Vec::new()
            } else {
                vec![(0, out_buf)]
            },
            out_buffers_c: Vec::new(),
            out_objects: Vec::new(),
            always_move_handles: false,
        }
    }

    fn handle_update_latest(&self, req: &IpcRequest<'_>) -> IpcResponse {
        if req.raw_in.len() < CHAR_INFO_SIZE.saturating_add(4) {
            return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
        }
        let Some(id) = read_uuid(req.raw_in, 0) else {
            return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
        };
        let Ok(guard) = self.state.lock() else {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
        };
        if let Some(rec) = guard.entries.iter().find(|r| r.create_id == id) {
            IpcResponse::ok_raw(rec.char_info.to_vec())
        } else {
            IpcResponse::err(MII_NOT_FOUND)
        }
    }

    fn handle_update_latest1(&self, req: &IpcRequest<'_>) -> IpcResponse {
        if !self.is_system {
            return IpcResponse::err(MII_PERMISSION_DENIED);
        }
        if req.raw_in.len() < STORE_DATA_SIZE.saturating_add(4) {
            return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
        }
        let Some(id) = read_uuid(req.raw_in, CORE_DATA_SIZE) else {
            return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
        };
        let Ok(guard) = self.state.lock() else {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
        };
        if let Some(rec) = guard.entries.iter().find(|r| r.create_id == id) {
            IpcResponse::ok_raw(rec.store_data.to_vec())
        } else {
            IpcResponse::err(MII_NOT_FOUND)
        }
    }

    fn handle_build_random(&self, req: &IpcRequest<'_>) -> IpcResponse {
        let (Some(age), Some(gender), Some(race)) = (
            read_u32_le(req.raw_in, 0),
            read_u32_le(req.raw_in, 4),
            read_u32_le(req.raw_in, 8),
        ) else {
            return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
        };
        if age > 3 || gender > 2 || race > 3 {
            return IpcResponse::err(MII_INVALID_ARGUMENT);
        }
        let Ok(mut guard) = self.state.lock() else {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
        };
        let info = guard.next_random_char_info(age, gender, race);
        IpcResponse::ok_raw(info.to_vec())
    }

    fn handle_build_default(req: &IpcRequest<'_>) -> IpcResponse {
        let Some(idx) = read_i32_le(req.raw_in, 0) else {
            return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
        };
        let Ok(idx_usize) = usize::try_from(idx) else {
            return IpcResponse::err(MII_INVALID_ARGUMENT);
        };
        if idx_usize >= DEFAULT_MII_COUNT {
            return IpcResponse::err(MII_INVALID_ARGUMENT);
        }
        IpcResponse::ok_raw(build_default_char_info(idx.cast_unsigned()).to_vec())
    }

    fn handle_find_index(&self, req: &IpcRequest<'_>) -> IpcResponse {
        if req.raw_in.len() < 17 {
            return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
        }
        let Some(id) = read_uuid(req.raw_in, 0) else {
            return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
        };
        let Ok(guard) = self.state.lock() else {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
        };
        let idx = guard
            .entries
            .iter()
            .position(|r| r.create_id == id)
            .map_or(-1_i32, |p| i32::try_from(p).unwrap_or(-1));
        IpcResponse::ok_raw(idx.to_le_bytes().to_vec())
    }

    fn handle_move(&self, req: &IpcRequest<'_>) -> IpcResponse {
        if !self.is_system {
            return IpcResponse::err(MII_PERMISSION_DENIED);
        }
        let (Some(id), Some(new_idx)) = (read_uuid(req.raw_in, 0), read_i32_le(req.raw_in, 16))
        else {
            return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
        };
        let Ok(mut guard) = self.state.lock() else {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
        };
        let Ok(new_idx_usize) = usize::try_from(new_idx) else {
            return IpcResponse::err(MII_INVALID_ARGUMENT);
        };
        if new_idx_usize >= guard.entries.len() {
            return IpcResponse::err(MII_INVALID_ARGUMENT);
        }
        let Some(pos) = guard.entries.iter().position(|r| r.create_id == id) else {
            return IpcResponse::err(MII_NOT_FOUND);
        };
        let rec = guard.entries.remove(pos);
        guard.entries.insert(new_idx_usize, rec);
        guard.update_counter = guard.update_counter.saturating_add(1);
        IpcResponse::ok()
    }

    fn handle_add_or_replace(&self, req: &IpcRequest<'_>) -> IpcResponse {
        if !self.is_system {
            return IpcResponse::err(MII_PERMISSION_DENIED);
        }
        let Some(raw_store) = req.raw_in.get(..STORE_DATA_SIZE) else {
            return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
        };
        let mut store = [0_u8; STORE_DATA_SIZE];
        store.copy_from_slice(raw_store);
        let rec = MiiRecord::from_store_data(store);
        let Ok(mut guard) = self.state.lock() else {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
        };
        if let Some(existing) = guard
            .entries
            .iter_mut()
            .find(|r| r.create_id == rec.create_id)
        {
            *existing = rec;
        } else {
            if guard.entries.len() >= MAX_MII_DATABASE_ENTRIES {
                return IpcResponse::err(MII_DATABASE_FULL);
            }
            guard.entries.push(rec);
        }
        guard.update_counter = guard.update_counter.saturating_add(1);
        IpcResponse::ok()
    }

    fn handle_delete(&self, req: &IpcRequest<'_>) -> IpcResponse {
        if !self.is_system {
            return IpcResponse::err(MII_PERMISSION_DENIED);
        }
        let Some(id) = read_uuid(req.raw_in, 0) else {
            return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
        };
        let Ok(mut guard) = self.state.lock() else {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
        };
        let Some(pos) = guard.entries.iter().position(|r| r.create_id == id) else {
            return IpcResponse::err(MII_NOT_FOUND);
        };
        guard.entries.remove(pos);
        guard.update_counter = guard.update_counter.saturating_add(1);
        IpcResponse::ok()
    }

    fn handle_get_index(&self, req: &IpcRequest<'_>) -> IpcResponse {
        if req.raw_in.len() < CHAR_INFO_SIZE {
            return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
        }
        let Some(id) = read_uuid(req.raw_in, 0) else {
            return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
        };
        let Ok(guard) = self.state.lock() else {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
        };
        if let Some(pos) = guard.entries.iter().position(|r| r.create_id == id) {
            IpcResponse::ok_raw((i32::try_from(pos).unwrap_or(-1)).to_le_bytes().to_vec())
        } else {
            IpcResponse::err(MII_NOT_FOUND)
        }
    }

    fn handle_convert(req: &IpcRequest<'_>) -> IpcResponse {
        let Some(v3) = req.raw_in.get(..VER3_STORE_DATA_SIZE) else {
            return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
        };
        let mut char_info = build_default_char_info(0);
        if let Some(id_slice) = v3.get(0x0C..0x16) {
            copy_slice_into(&mut char_info, 0, id_slice);
        }
        IpcResponse::ok_raw(char_info.to_vec())
    }

    fn handle_convert_core_to_char(req: &IpcRequest<'_>) -> IpcResponse {
        let Some(core) = req.raw_in.get(..CORE_DATA_SIZE) else {
            return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
        };
        let mut char_info = [0_u8; CHAR_INFO_SIZE];
        if let Some(nick) = core.get(0x1C..0x30) {
            copy_slice_into(&mut char_info, 0x10, nick);
        }
        IpcResponse::ok_raw(char_info.to_vec())
    }

    fn handle_convert_char_to_core(req: &IpcRequest<'_>) -> IpcResponse {
        let Some(ch) = req.raw_in.get(..CHAR_INFO_SIZE) else {
            return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
        };
        let mut core_data = [0_u8; CORE_DATA_SIZE];
        if let Some(nick) = ch.get(0x10..0x24) {
            copy_slice_into(&mut core_data, 0x1C, nick);
        }
        IpcResponse::ok_raw(core_data.to_vec())
    }

    fn handle_append(&self, req: &IpcRequest<'_>) -> IpcResponse {
        let Some(raw_ch) = req.raw_in.get(..CHAR_INFO_SIZE) else {
            return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
        };
        let mut char_info = [0_u8; CHAR_INFO_SIZE];
        char_info.copy_from_slice(raw_ch);
        let rec = MiiRecord::from_char_info(char_info);
        let Ok(mut guard) = self.state.lock() else {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
        };
        if guard.entries.len() >= MAX_MII_DATABASE_ENTRIES {
            return IpcResponse::err(MII_DATABASE_FULL);
        }
        guard.entries.push(rec);
        guard.update_counter = guard.update_counter.saturating_add(1);
        IpcResponse::ok()
    }
}

impl ServiceHandler for MiiDatabaseService {
    crate::ipc::saved_service!(MiiDatabaseService);

    fn service_name(&self) -> &'static str {
        self.service_name
    }

    fn interface_name(&self) -> &'static str {
        "nn::mii::detail::IDatabaseService"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        MII_DATABASE_COMMANDS
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        match req.cmd_id {
            0 => self.handle_is_updated(req),
            1 => {
                let Ok(guard) = self.state.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                IpcResponse::ok_raw(vec![u8::from(
                    guard.entries.len() >= MAX_MII_DATABASE_ENTRIES,
                )])
            }
            2 => self.handle_get_count(req),
            3 => self.handle_get_list(req, CHAR_INFO_ELEMENT_SIZE, false, true),
            4 => self.handle_get_list(req, CHAR_INFO_SIZE, false, false),
            5 => self.handle_update_latest(req),
            6 => self.handle_build_random(req),
            7 => Self::handle_build_default(req),
            8 => self.handle_get_list(req, STORE_DATA_ELEMENT_SIZE, true, true),
            9 => self.handle_get_list(req, STORE_DATA_SIZE, true, false),
            10 => self.handle_update_latest1(req),
            11 => self.handle_find_index(req),
            12 => self.handle_move(req),
            13 => self.handle_add_or_replace(req),
            14 => self.handle_delete(req),
            15..=17 => IpcResponse::err(MII_TEST_MODE_ONLY),
            20 => {
                if !self.is_system {
                    return IpcResponse::err(MII_PERMISSION_DENIED);
                }
                IpcResponse::ok_raw(vec![0_u8])
            }
            21 => self.handle_get_index(req),
            22 => {
                let Some(ver) = read_u32_le(req.raw_in, 0) else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                let Ok(mut guard) = self.state.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                guard.interface_version = ver;
                IpcResponse::ok()
            }
            23 => {
                ctx.record_stub_ok(self.interface_name(), 23);
                Self::handle_convert(req)
            }
            24 => {
                ctx.record_stub_ok(self.interface_name(), 24);
                Self::handle_convert_core_to_char(req)
            }
            25 => {
                ctx.record_stub_ok(self.interface_name(), 25);
                Self::handle_convert_char_to_core(req)
            }
            26 => self.handle_append(req),
            _ => {
                ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
                IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
            }
        }
    }
}

/// Horizon OS `miiimg` (`IImageDatabaseService`) offline empty image database.
#[derive(Debug, viberden_state::SaveState)]
pub struct MiiImageDatabaseService {
    state: Arc<Mutex<MiiState>>,
}

impl Default for MiiImageDatabaseService {
    fn default() -> Self {
        Self::new()
    }
}

impl MiiImageDatabaseService {
    /// Creates a new `miiimg` service with fresh state.
    #[must_use]
    pub fn new() -> Self {
        Self {
            state: Arc::new(Mutex::new(MiiState::new())),
        }
    }

    /// Creates a `miiimg` service sharing `state`.
    #[must_use]
    pub const fn with_state(state: Arc<Mutex<MiiState>>) -> Self {
        Self { state }
    }
}

impl ServiceHandler for MiiImageDatabaseService {
    crate::ipc::saved_service!(MiiImageDatabaseService);

    fn service_name(&self) -> &'static str {
        "miiimg"
    }

    fn interface_name(&self) -> &'static str {
        "nn::mii::detail::IImageDatabaseService"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        MII_IMAGE_DATABASE_COMMANDS
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        match req.cmd_id {
            0 => IpcResponse::ok(),
            11 => {
                let Ok(guard) = self.state.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                IpcResponse::ok_raw(guard.image_count.to_le_bytes().to_vec())
            }
            _ => {
                ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
                IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use viberden_hw_spec::PlatformFacts;

    use super::*;
    use crate::ipc::IpcRouter;
    use crate::ipc::wire::BufferDescriptorABW;
    use crate::services::test_harness::{
        BUF_B0_VA, MockGuestMem, build_cmif_req, make_kernel, open_direct_session,
        resolve_move_session, send_cmif,
    };

    /// A game refuses the whole Mii when one field is out of its range or the id is not a random one.
    #[test]
    fn built_in_and_random_miis_are_complete_and_valid() {
        // Largest value of each field from `font_region` to `mole_y` (`CharInfo::Verify`).
        let limits: [u8; 49] = [
            3, 11, 1, 127, 127, 1, 3, 11, 9, 11, 11, 131, 99, 1, 59, 99, 7, 6, 7, 12, 18, 23, 99,
            8, 6, 11, 12, 18, 17, 8, 18, 35, 99, 8, 6, 18, 99, 5, 5, 8, 16, 19, 99, 7, 20, 1, 8,
            16, 30,
        ];
        let mut ids = std::collections::BTreeSet::new();
        let mut check = |mii: [u8; CHAR_INFO_SIZE]| {
            assert_eq!((mii[6] >> 4, mii[8] >> 6), (4, 2), "random UUID");
            assert!(ids.insert(mii[..16].to_vec()), "each has its own id");
            assert_eq!(mii[16..32], *b"n\0o\0 \0n\0a\0m\0e\0\0\0");
            for (at, (value, limit)) in mii[0x26..].iter().zip(limits).enumerate() {
                assert!(*value <= limit, "field {at}: {value} > {limit}");
            }
            assert!(mii[0x41] >= 3, "eyebrow_y starts at 3");
            // Sizes no Mii of the console has at zero, and the drawn parts.
            assert!(
                [0x36, 0x3D, 0x43, 0x47, 0x4D, 0x51, 0x54]
                    .iter()
                    .all(|at| mii[*at] > 0)
            );
        };
        for index in 0..6 {
            check(build_default_char_info(index));
        }
        let mut state = MiiState::new();
        let mut hair = std::collections::BTreeSet::new();
        for (age, gender, race) in (0..48).map(|i| (i % 4, i / 4 % 3, i / 12)) {
            for _ in 0..40 {
                let mii = state.next_random_char_info(age, gender, race);
                check(mii);
                hair.insert(mii[0x31]);
                if gender < 2 {
                    assert_eq!(u32::from(mii[0x28]), gender);
                }
                let shaved = mii[0x4B] == 0 && mii[0x4C] == 0;
                assert!(shaved || (mii[0x28] == 0 && age != 0), "only grown men");
            }
        }
        assert!(hair.len() > 50, "drawn from the tables: {}", hair.len());
        // The same session makes the same Miis again.
        let again = |mut state: MiiState| state.next_random_char_info(3, 2, 3);
        assert_eq!(again(MiiState::new()), again(MiiState::new()));
    }

    #[test]
    fn mii_user_database_query_and_build_roundtrip() {
        let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH1);
        let mut router = IpcRouter::new().unwrap();
        let state = Arc::new(Mutex::new(MiiState::new()));
        let state_ref = Arc::clone(&state);
        router
            .registry_mut()
            .register("mii:u", move || {
                Box::new(MiiStaticService::with_state(
                    "mii:u",
                    false,
                    Arc::clone(&state_ref),
                ))
            })
            .unwrap();
        router
            .registry_mut()
            .register("miiimg", || Box::new(MiiImageDatabaseService::new()))
            .unwrap();

        let (_gh, root_sess) = open_direct_session(&mut kernel, &mut router, "mii:u");
        let mut mem = MockGuestMem::new();

        let db_resp = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            root_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 0, &[]),
        );
        assert_eq!(db_resp.result, ResultCode::SUCCESS);
        let db_sess = resolve_move_session(&kernel, *db_resp.move_handles.first().unwrap());

        // One Mii made by the user, besides the six built in.
        let made = MiiRecord::from_char_info([0x55; CHAR_INFO_SIZE]);
        state.lock().unwrap().entries.push(made);
        let mut ask = |cmd: u32, source: u32, room: usize| {
            let b0 = [BufferDescriptorABW {
                address: BUF_B0_VA,
                size: u64::try_from(room).unwrap(),
                flags: 0,
            }];
            let answer = send_cmif(
                &mut router,
                &mut kernel,
                caller,
                db_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &b0, &[], cmd, &source.to_le_bytes()),
            );
            let count = answer.raw_out.get(..4).map(|b| b.try_into().unwrap());
            (
                answer.result,
                count.map(u32::from_le_bytes),
                mem.read_raw(BUF_B0_VA, room),
            )
        };
        for (source, count) in [(0, 0), (1, 1), (2, 6), (3, 7)] {
            let (result, counted, _) = ask(2, source, 0);
            assert_eq!((result, counted), (ResultCode::SUCCESS, Some(count)));
            // Every form of the list has that many, each with the source it came from.
            for (cmd, size, source_at) in [
                (3, CHAR_INFO_ELEMENT_SIZE, Some(CHAR_INFO_SIZE)),
                (4, CHAR_INFO_SIZE, None),
                (8, STORE_DATA_ELEMENT_SIZE, Some(STORE_DATA_SIZE)),
                (9, STORE_DATA_SIZE, None),
            ] {
                let (result, listed, bytes) = ask(cmd, source, size * 7);
                assert_eq!((result, listed), (ResultCode::SUCCESS, Some(count)));
                let Some(at) = source_at else { continue };
                let sources: Vec<u8> = bytes.chunks(size).map(|mii| mii[at]).collect();
                let expected: &[u8] = match source {
                    1 => &[0],
                    2 => &[1; 6],
                    3 => &[0, 1, 1, 1, 1, 1, 1],
                    _ => &[],
                };
                assert_eq!(&sources[..expected.len()], expected);
            }
        }
        let (_, _, listed) = ask(3, 2, CHAR_INFO_ELEMENT_SIZE * 6);
        for (index, mii) in (0_u32..).zip(listed.chunks(CHAR_INFO_ELEMENT_SIZE)) {
            assert_eq!(mii[..CHAR_INFO_SIZE], build_default_char_info(index));
        }
        assert_eq!(
            ask(4, 2, CHAR_INFO_SIZE * 5).0,
            MII_INVALID_ARGUMENT_SIZE,
            "five places for six Miis"
        );

        let def = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            db_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 7, &0_i32.to_le_bytes()),
        );
        assert_eq!(def.result, ResultCode::SUCCESS);
        assert!(def.raw_out.len() >= CHAR_INFO_SIZE);

        let bad_def = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            db_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 7, &99_i32.to_le_bytes()),
        );
        assert_eq!(bad_def.result, MII_INVALID_ARGUMENT);

        let (_igh, img_sess) = open_direct_session(&mut kernel, &mut router, "miiimg");
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                img_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 0, &[]),
            )
            .result,
            ResultCode::SUCCESS
        );
        let img_cnt = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            img_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 11, &[]),
        );
        assert_eq!(img_cnt.result, ResultCode::SUCCESS);
        assert_eq!(
            u32::from_le_bytes(img_cnt.raw_out.get(..4).unwrap().try_into().unwrap()),
            0
        );
    }

    #[test]
    fn mii_mutation_and_conversion() {
        let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH1);
        let mut router = IpcRouter::new().unwrap();
        let state = Arc::new(Mutex::new(MiiState::new()));
        let s_u = Arc::clone(&state);
        router
            .registry_mut()
            .register("mii:u", move || {
                Box::new(MiiStaticService::with_state(
                    "mii:u",
                    false,
                    Arc::clone(&s_u),
                ))
            })
            .unwrap();
        let mut mem = MockGuestMem::new();

        let (_gh_u, u_root) = open_direct_session(&mut kernel, &mut router, "mii:u");
        let u_mh = *send_cmif(
            &mut router,
            &mut kernel,
            caller,
            u_root,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 0, &[]),
        )
        .move_handles
        .first()
        .unwrap();
        let u_db = resolve_move_session(&kernel, u_mh);

        let rnd = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            u_db,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 6, &[0_u8; 12]),
        );
        assert_eq!(rnd.result, ResultCode::SUCCESS);
        assert!(rnd.raw_out.len() >= CHAR_INFO_SIZE);

        let app = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            u_db,
            &mut mem,
            &build_cmif_req(
                false,
                &[],
                &[],
                &[],
                &[],
                &[],
                26,
                rnd.raw_out.get(..CHAR_INFO_SIZE).unwrap(),
            ),
        );
        assert_eq!(app.result, ResultCode::SUCCESS);
        assert_eq!(state.lock().unwrap().len(), 1);

        // IsUpdated(1) -> true then false.
        let upd1 = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            u_db,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 0, &1_u32.to_le_bytes()),
        );
        assert_eq!(upd1.raw_out.first().copied().unwrap(), 1);
        let upd2 = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            u_db,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 0, &1_u32.to_le_bytes()),
        );
        assert_eq!(upd2.raw_out.first().copied().unwrap(), 0);

        // Convert(Ver3StoreData) -> CharInfo.
        let conv = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            u_db,
            &mut mem,
            &build_cmif_req(
                false,
                &[],
                &[],
                &[],
                &[],
                &[],
                23,
                &[0xAA_u8; VER3_STORE_DATA_SIZE],
            ),
        );
        assert_eq!(conv.result, ResultCode::SUCCESS);
        assert!(conv.raw_out.len() >= CHAR_INFO_SIZE);
    }

    #[test]
    fn mii_system_permissions() {
        let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH1);
        let mut router = IpcRouter::new().unwrap();
        let state = Arc::new(Mutex::new(MiiState::new()));
        let s_u = Arc::clone(&state);
        let s_e = Arc::clone(&state);
        router
            .registry_mut()
            .register("mii:u", move || {
                Box::new(MiiStaticService::with_state(
                    "mii:u",
                    false,
                    Arc::clone(&s_u),
                ))
            })
            .unwrap();
        router
            .registry_mut()
            .register("mii:e", move || {
                Box::new(MiiStaticService::with_state(
                    "mii:e",
                    true,
                    Arc::clone(&s_e),
                ))
            })
            .unwrap();
        let mut mem = MockGuestMem::new();

        let (_gh_u, u_root) = open_direct_session(&mut kernel, &mut router, "mii:u");
        let u_mh = *send_cmif(
            &mut router,
            &mut kernel,
            caller,
            u_root,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 0, &[]),
        )
        .move_handles
        .first()
        .unwrap();
        let u_db = resolve_move_session(&kernel, u_mh);
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                u_db,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 14, &[0x55_u8; 16]),
            )
            .result,
            MII_PERMISSION_DENIED
        );

        let (_gh_e, e_root) = open_direct_session(&mut kernel, &mut router, "mii:e");
        let e_mh = *send_cmif(
            &mut router,
            &mut kernel,
            caller,
            e_root,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 0, &[]),
        )
        .move_handles
        .first()
        .unwrap();
        let e_db = resolve_move_session(&kernel, e_mh);
        let mut store = [0_u8; STORE_DATA_SIZE];
        store
            .get_mut(CORE_DATA_SIZE..CORE_DATA_SIZE.saturating_add(16))
            .unwrap()
            .copy_from_slice(&[0x55_u8; 16]);
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                e_db,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 13, &store),
            )
            .result,
            ResultCode::SUCCESS
        );
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                e_db,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 14, &[0x55_u8; 16]),
            )
            .result,
            ResultCode::SUCCESS
        );
    }
}
