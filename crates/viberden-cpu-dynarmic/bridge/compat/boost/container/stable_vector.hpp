// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <cstddef>
#include <memory>
#include <new>
#include <utility>

namespace boost::container {

// Pointer-stable container with exact 3-pointer (24-byte on x64) footprint across
// MSVC Debug/Release and GCC/Clang (preserves `static_assert(sizeof(IR::Block) == 4096)`).
template <typename T>
class stable_vector {
public:
    using value_type = T;
    using size_type = std::size_t;
    using reference = T&;
    using const_reference = const T&;

    stable_vector() noexcept = default;
    stable_vector(const stable_vector&) = delete;
    stable_vector& operator=(const stable_vector&) = delete;

    stable_vector(stable_vector&& other) noexcept
        : data_(other.data_), size_(other.size_), cap_(other.cap_) {
        other.data_ = nullptr;
        other.size_ = 0;
        other.cap_ = 0;
    }

    stable_vector& operator=(stable_vector&& other) noexcept {
        if (this != &other) {
            clear();
            delete[] data_;
            data_ = other.data_;
            size_ = other.size_;
            cap_ = other.cap_;
            other.data_ = nullptr;
            other.size_ = 0;
            other.cap_ = 0;
        }
        return *this;
    }

    ~stable_vector() {
        clear();
        delete[] data_;
    }

    [[nodiscard]] size_type size() const noexcept { return size_; }
    [[nodiscard]] bool empty() const noexcept { return size_ == 0; }

    [[nodiscard]] reference operator[](size_type idx) noexcept { return *data_[idx]; }
    [[nodiscard]] const_reference operator[](size_type idx) const noexcept { return *data_[idx]; }

    [[nodiscard]] reference front() noexcept { return *data_[0]; }
    [[nodiscard]] const_reference front() const noexcept { return *data_[0]; }
    [[nodiscard]] reference back() noexcept { return *data_[size_ - 1]; }
    [[nodiscard]] const_reference back() const noexcept { return *data_[size_ - 1]; }

    template <typename... Args>
    reference emplace_back(Args&&... args) {
        if (size_ == cap_) {
            grow();
        }
        T* elem = new T(std::forward<Args>(args)...);
        data_[size_++] = elem;
        return *elem;
    }

    void push_back(const T& value) { emplace_back(value); }
    void push_back(T&& value) { emplace_back(std::move(value)); }

    void clear() noexcept {
        for (size_type i = 0; i < size_; ++i) {
            delete data_[i];
        }
        size_ = 0;
    }

private:
    void grow() {
        const size_type new_cap = cap_ == 0 ? 8 : cap_ * 2;
        T** new_data = new T*[new_cap];
        for (size_type i = 0; i < size_; ++i) {
            new_data[i] = data_[i];
        }
        delete[] data_;
        data_ = new_data;
        cap_ = new_cap;
    }

    T** data_ = nullptr;
    size_type size_ = 0;
    size_type cap_ = 0;
};

}  // namespace boost::container
