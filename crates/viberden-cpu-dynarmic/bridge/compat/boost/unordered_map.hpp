// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <unordered_map>

namespace boost {
template <typename... Args>
using unordered_map = std::unordered_map<Args...>;

template <typename... Args>
using unordered_multimap = std::unordered_multimap<Args...>;
}  // namespace boost
