// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <cstddef>
#include <initializer_list>
#include <memory>
#include <new>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace boost::container {

template <typename T, std::size_t Capacity>
class static_vector {
public:
    using value_type = T;
    using size_type = std::size_t;
    using difference_type = std::ptrdiff_t;
    using reference = T&;
    using const_reference = const T&;
    using pointer = T*;
    using const_pointer = const T*;
    using iterator = T*;
    using const_iterator = const T*;

    constexpr static_vector() noexcept = default;

    explicit static_vector(size_type count) {
        resize(count);
    }

    static_vector(size_type count, const T& value) {
        resize(count, value);
    }

    static_vector(std::initializer_list<T> init) {
        for (const auto& item : init) {
            push_back(item);
        }
    }

    static_vector(const static_vector& other) {
        for (size_type i = 0; i < other.size_; ++i) {
            emplace_back(other[i]);
        }
    }

    static_vector(static_vector&& other) noexcept(std::is_nothrow_move_constructible_v<T>) {
        for (size_type i = 0; i < other.size_; ++i) {
            emplace_back(std::move(other[i]));
        }
        other.clear();
    }

    static_vector& operator=(const static_vector& other) {
        if (this != &other) {
            clear();
            for (size_type i = 0; i < other.size_; ++i) {
                emplace_back(other[i]);
            }
        }
        return *this;
    }

    static_vector& operator=(static_vector&& other) noexcept(std::is_nothrow_move_constructible_v<T>) {
        if (this != &other) {
            clear();
            for (size_type i = 0; i < other.size_; ++i) {
                emplace_back(std::move(other[i]));
            }
            other.clear();
        }
        return *this;
    }

    ~static_vector() {
        clear();
    }

    [[nodiscard]] pointer data() noexcept {
        return std::launder(reinterpret_cast<T*>(storage_));
    }
    [[nodiscard]] const_pointer data() const noexcept {
        return std::launder(reinterpret_cast<const T*>(storage_));
    }

    [[nodiscard]] size_type size() const noexcept { return size_; }
    [[nodiscard]] static constexpr size_type capacity() noexcept { return Capacity; }
    [[nodiscard]] static constexpr size_type max_size() noexcept { return Capacity; }
    [[nodiscard]] bool empty() const noexcept { return size_ == 0; }
    [[nodiscard]] bool full() const noexcept { return size_ == Capacity; }

    [[nodiscard]] reference operator[](size_type idx) noexcept { return data()[idx]; }
    [[nodiscard]] const_reference operator[](size_type idx) const noexcept { return data()[idx]; }

    [[nodiscard]] reference front() noexcept { return data()[0]; }
    [[nodiscard]] const_reference front() const noexcept { return data()[0]; }
    [[nodiscard]] reference back() noexcept { return data()[size_ - 1]; }
    [[nodiscard]] const_reference back() const noexcept { return data()[size_ - 1]; }

    [[nodiscard]] iterator begin() noexcept { return data(); }
    [[nodiscard]] const_iterator begin() const noexcept { return data(); }
    [[nodiscard]] const_iterator cbegin() const noexcept { return data(); }
    [[nodiscard]] iterator end() noexcept { return data() + size_; }
    [[nodiscard]] const_iterator end() const noexcept { return data() + size_; }
    [[nodiscard]] const_iterator cend() const noexcept { return data() + size_; }

    template <typename... Args>
    reference emplace_back(Args&&... args) {
        if (size_ >= Capacity) {
            throw std::bad_alloc();
        }
        T* slot = reinterpret_cast<T*>(storage_) + size_;
        std::construct_at(slot, std::forward<Args>(args)...);
        ++size_;
        return *slot;
    }

    void push_back(const T& value) { emplace_back(value); }
    void push_back(T&& value) { emplace_back(std::move(value)); }

    void pop_back() noexcept {
        if (size_ > 0) {
            --size_;
            std::destroy_at(data() + size_);
        }
    }

    void clear() noexcept {
        while (size_ > 0) {
            pop_back();
        }
    }

    void resize(size_type new_size) {
        if (new_size > Capacity) {
            throw std::bad_alloc();
        }
        while (size_ > new_size) {
            pop_back();
        }
        while (size_ < new_size) {
            emplace_back();
        }
    }

    void resize(size_type new_size, const T& value) {
        if (new_size > Capacity) {
            throw std::bad_alloc();
        }
        while (size_ > new_size) {
            pop_back();
        }
        while (size_ < new_size) {
            emplace_back(value);
        }
    }

private:
    alignas(T) std::byte storage_[Capacity * sizeof(T)];
    size_type size_ = 0;
};

}  // namespace boost::container
