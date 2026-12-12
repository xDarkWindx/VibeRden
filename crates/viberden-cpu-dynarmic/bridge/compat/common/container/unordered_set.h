// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <cstddef>
#include <functional>
#include <tuple>
#include <unordered_set>

#include "common/container/unordered_map.h"

namespace Common {

template <typename Key,
          typename Hash = detail::HashImpl<Key>,
          typename KeyEqual = std::equal_to<Key>,
          typename Allocator = std::allocator<Key>>
using unordered_set = std::unordered_set<Key, Hash, KeyEqual, Allocator>;

}  // namespace Common
