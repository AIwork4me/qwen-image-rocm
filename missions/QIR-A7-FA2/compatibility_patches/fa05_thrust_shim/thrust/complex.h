#pragma once
// QIR-A7-FA2 build compatibility: minimal self-contained thrust/complex.
//
// torch/include/torch/headeronly/util/complex.h pulls <thrust/complex.h> under
// __HIPCC__ and references exactly three thrust symbols (verified by grep):
//   thrust::complex<T> (conversion interop with c10::complex),
//   thrust::polar(r, theta), thrust::abs(c).
// The venv ROCm-10.2 SDK ships no usable cub/cccl companion for its thrust
// tree, so we provide a small standalone implementation with the same value
// semantics. The FlashAttention kernels under test perform no complex
// arithmetic; this header exists solely so the torch extension compiles.
#include <cmath>
#include <complex>
#include <cstddef>

namespace thrust {

template <typename T>
class complex {
public:
    complex() = default;
    complex(const T& re, const T& im = T()) : re_(re), im_(im) {}
    complex(const complex&) = default;
    complex(complex&&) = default;
    complex& operator=(const complex&) = default;
    complex& operator=(complex&&) = default;

    template <typename U>
    complex(const std::complex<U>& other) : re_(other.real()), im_(other.imag()) {}
    template <typename U>
    complex& operator=(const std::complex<U>& other) {
        re_ = other.real(); im_ = other.imag(); return *this;
    }
    template <typename U>
    complex(const complex<U>& other) : re_(other.real()), im_(other.imag()) {}
    template <typename U>
    complex& operator=(const complex<U>& other) {
        re_ = other.real(); im_ = other.imag(); return *this;
    }

    T real() const { return re_; }
    T imag() const { return im_; }
    void real(T v) { re_ = v; }
    void imag(T v) { im_ = v; }

    complex<T> operator-() const { return complex<T>(-re_, -im_); }

    complex<T>& operator+=(const complex<T>& o) { re_ += o.re_; im_ += o.im_; return *this; }
    complex<T>& operator-=(const complex<T>& o) { re_ -= o.re_; im_ -= o.im_; return *this; }
    complex<T>& operator*=(const complex<T>& o) {
        T r = re_ * o.re_ - im_ * o.im_;
        T i = re_ * o.im_ + im_ * o.re_;
        re_ = r; im_ = i; return *this;
    }
    complex<T>& operator/=(const complex<T>& o) {
        T d = o.re_ * o.re_ + o.im_ * o.im_;
        T r = (re_ * o.re_ + im_ * o.im_) / d;
        T i = (im_ * o.re_ - re_ * o.im_) / d;
        re_ = r; im_ = i; return *this;
    }

    operator std::complex<T>() const { return std::complex<T>(re_, im_); }

private:
    T re_{}, im_{};
};

#define QIR_FA2_THRUST_COMPLEX_OPS(OP)                                              \
    template <typename T>                                                           \
    complex<T> operator OP(const complex<T>& a, const complex<T>& b) {              \
        complex<T> r(a); r OP## = b; return r;                                      \
    }
QIR_FA2_THRUST_COMPLEX_OPS(+)
QIR_FA2_THRUST_COMPLEX_OPS(-)
QIR_FA2_THRUST_COMPLEX_OPS(*)
QIR_FA2_THRUST_COMPLEX_OPS(/)
#undef QIR_FA2_THRUST_COMPLEX_OPS

template <typename T>
complex<T> polar(const T& r, const T& theta = T()) {
    return complex<T>(r * std::cos(theta), r * std::sin(theta));
}

template <typename T>
T abs(const complex<T>& c) {
    return std::sqrt(c.real() * c.real() + c.imag() * c.imag());
}

// c10/util/complex_math.h references the full thrust complex math surface at
// template-definition parse time, so every name must exist. Bodies delegate to
// std::complex (host); device instantiation is never reached by the attention
// kernels under test.
#define QIR_FA2_THRUST_MATH_FN(name)                                               \
    template <typename T>                                                          \
    std::complex<T> name(const complex<T>& c) {                                    \
        return std::name(static_cast<std::complex<T>>(c));                          \
    }                                                                              \
    template <typename T>                                                          \
    std::complex<T> name(const std::complex<T>& c) {                               \
        return std::name(c);                                                        \
    }
QIR_FA2_THRUST_MATH_FN(acos)
QIR_FA2_THRUST_MATH_FN(acosh)
QIR_FA2_THRUST_MATH_FN(asin)
QIR_FA2_THRUST_MATH_FN(asinh)
QIR_FA2_THRUST_MATH_FN(atan)
QIR_FA2_THRUST_MATH_FN(atanh)
QIR_FA2_THRUST_MATH_FN(cos)
QIR_FA2_THRUST_MATH_FN(cosh)
QIR_FA2_THRUST_MATH_FN(exp)
QIR_FA2_THRUST_MATH_FN(log)
QIR_FA2_THRUST_MATH_FN(log10)
QIR_FA2_THRUST_MATH_FN(sin)
QIR_FA2_THRUST_MATH_FN(sinh)
QIR_FA2_THRUST_MATH_FN(sqrt)
QIR_FA2_THRUST_MATH_FN(tan)
QIR_FA2_THRUST_MATH_FN(tanh)
#undef QIR_FA2_THRUST_MATH_FN

template <typename T, typename U>
std::complex<T> pow(const complex<T>& a, const U& b) {
    return std::pow(static_cast<std::complex<T>>(a), b);
}
template <typename T>
std::complex<T> pow(const complex<T>& a, const complex<T>& b) {
    return std::pow(static_cast<std::complex<T>>(a), static_cast<std::complex<T>>(b));
}
template <typename T, typename U>
std::complex<U> pow(const U& a, const complex<T>& b) {
    return std::pow(a, static_cast<std::complex<T>>(b));
}

}  // namespace thrust
