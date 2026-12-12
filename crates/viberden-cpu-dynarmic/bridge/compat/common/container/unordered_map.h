// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <unordered_map>

namespace Common {
template <typename Key,
          typename T,
          typename Hash = std::hash<Key>,
          typename KeyEqual = std::equal_to<Key>,
          typename Allocator = std::allocator<std::pair<const Key, T>>>
using unordered_map = std::unordered_map<Key, T, Hash, KeyEqual, Allocator>;
}  // namespace Common
