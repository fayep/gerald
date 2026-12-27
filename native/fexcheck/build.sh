#!/bin/bash
# Build fexcheck against FEXCore from gerald's FEX submodule (third_party/FEX: fayep/FEX, the branch the 7th Guest
# port compiles with). FEX is built as the port builds it (ARM64EC code generation), into build/fex; fexcheck
# lands in build/fexcheck.
set -euo pipefail
G="$(cd "$(dirname "$0")/../.." && pwd)"; FX="$G/third_party/FEX"; FB="$G/build/fex"
git -C "$G" submodule update --init third_party/FEX
git -C "$FX" submodule update --init External/fmt External/xxhash External/range-v3 External/unordered_dense \
    Source/Common/cpp-optparse External/vixl
F="-DARCHITECTURE_arm64ec=1"; mkdir -p "$G/build"
[ -f "$FB/build.ninja" ] || cmake -G Ninja -S "$FX" -B "$FB" -DCMAKE_BUILD_TYPE=RelWithDebInfo \
    -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ -DCMAKE_C_FLAGS="$F" -DCMAKE_CXX_FLAGS="$F" \
    -DTUNE_CPU=apple-m1 -DBUILD_TESTING=OFF -DBUILD_THUNKS=OFF -DBUILD_FEXCONFIG=OFF -DENABLE_JEMALLOC_GLIBC_ALLOC=OFF \
    -DENABLE_CCACHE=OFF -DCMAKE_DISABLE_FIND_PACKAGE_fmt=ON -DCMAKE_DISABLE_FIND_PACKAGE_xxhash=ON \
    -DCMAKE_DISABLE_FIND_PACKAGE_range-v3=ON > "$G/build/fex-cmake.log" 2>&1 \
    || { echo "FEX cmake failed: build/fex-cmake.log"; exit 1; }
ninja -C "$FB" FEXCore Common CommonTools JemallocDummy fmt > "$G/build/fex-ninja.log" 2>&1 \
    || { echo "FEX build failed: build/fex-ninja.log"; exit 1; }
INC=""; for p in "$FB/FEXCore/Source" "$FB/generated" "$FB/include" "$FB/Source" "$FX/CodeEmitter" \
    "$FX/External/cephes/include" "$FX/External/SoftFloat-3e/include" "$FX/External/unordered_dense/include" \
    "$FX/FEXCore/include" "$FX/FEXCore/Source" "$FX/FEXCore/Source/IncludePrivate" "$FX/FEXHeaderUtils" "$FX/Source" \
    "$FX/Source/Tools/CommonTools" "$FX/External/fmt/include"; do INC="$INC -I$p"; done
LIBS=$(cd "$FB" && find . -name "*.a" | grep -E "libCommonTools|libCommon\.a|libFEXCore\.a|libFEXCore_Base|libJemallocDummy|libfmt|libxxhash|libtiny-json|libsoftfloat|libcephes|libcpp-optparse|libvixl" | sed "s|^\.|$FB|")
clang++ -std=gnu++20 -O2 -w -DARCHITECTURE_arm64=1 -DARCHITECTURE_arm64ec=1 -DNDEBUG $INC \
    -c "$G/native/fexcheck/fexcheck.cpp" -o "$G/build/fexcheck.o"
clang++ "$G/build/fexcheck.o" $LIBS -o "$G/build/fexcheck"
echo "built $G/build/fexcheck"
