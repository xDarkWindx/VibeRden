// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <set>

namespace boost::container {

template <typename Key, typename Compare = std::less<Key>, typename Allocator = std::allocator<Key>>
using flat_set = std::set<Key, Compare, Allocator>;

}  // namespace boost::container
