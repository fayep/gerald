// SPDX-License-Identifier: MIT
// fexcheck: ask FEX's own decoder which x86-64 instructions it can translate.
//
//   FEX_HOSTFEATURES=<hex> fexcheck <image.dll|exe>  < rvas (hex, one a line)
//
// For each rva, decodes the one instruction there with FEXCore's Frontend::Decoder, set up as a translation
// would be (the target device's pinned host features decide which tables and handlers exist: AVX, TSX...), and
// prints "rva status" for each one FEX would not translate: invalid, unimplemented, noexec, partial, breakpoint.
// Instructions it accepts print nothing. This is gerald code linked against FEXCore (third_party/FEX); FEX itself
// is not changed.
#include <FEXCore/Config/Config.h>
#include <FEXCore/Core/Context.h>
#include <FEXCore/Core/CoreState.h>
#include <FEXCore/Core/HostFeatures.h>
#include <FEXCore/Debug/InternalThreadState.h>
#include <FEXCore/HLE/SyscallHandler.h>
#include <FEXCore/Utils/LogManager.h>
#include "Interface/Core/Frontend.h"
#include <Common/Config.h>
#include <PortabilityInfo.h>
#include <DummyHandlers.h>

#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>
#include <pthread.h>
#include <sys/mman.h>

namespace {
struct Section {
  uint64_t Base, Size;
  bool Exec;
};
std::vector<Section> Sections;

class ImageSyscallHandler final : public FEX::DummyHandlers::DummySyscallHandler {
public:
  // only the image's executable sections are code: anything else decodes as NOEXEC, as in a translation
  FEXCore::HLE::ExecutableRangeInfo QueryGuestExecutableRange(FEXCore::Core::InternalThreadState*, uint64_t Address) override {
    for (auto& S : Sections) {
      if (S.Exec && Address >= S.Base && Address < S.Base + S.Size) {
        return {S.Base, S.Size, false};
      }
    }
    return {0, 0, false};
  }
};

FEXCore::Core::CPUState::gdt_segment gdt[32] {};

void Quiet(LogMan::DebugLevels, const char*) {}
void Assert(const char* Message) {
  fprintf(stderr, "fexcheck: FEX assert: %s\n", Message);
}

uint32_t U32(const std::vector<uint8_t>& D, size_t O) {
  uint32_t V;
  memcpy(&V, &D[O], 4);
  return V;
}
uint16_t U16(const std::vector<uint8_t>& D, size_t O) {
  uint16_t V;
  memcpy(&V, &D[O], 2);
  return V;
}
} // namespace

int main(int argc, char** argv) {
  if (argc != 2) {
    fprintf(stderr, "usage: FEX_HOSTFEATURES=<hex> %s <image>  < rvas\n", argv[0]);
    return 2;
  }
  const char* Env = getenv("FEX_HOSTFEATURES");
  if (!Env || !*Env) {
    fprintf(stderr, "fexcheck: FEX_HOSTFEATURES=<hex> is required: the target device's feature bits\n");
    return 2;
  }
  LogMan::Throw::InstallHandler(Assert);
  LogMan::Msg::InstallHandler(Quiet);

  // the PE, laid out by section at fresh memory: guest addresses are host addresses, as in an ARM64EC process
  std::ifstream F(argv[1], std::ios::binary);
  std::vector<uint8_t> D((std::istreambuf_iterator<char>(F)), {});
  if (D.size() < 0x40 || D[0] != 'M' || D[1] != 'Z') {
    fprintf(stderr, "fexcheck: %s is not a PE image\n", argv[1]);
    return 2;
  }
  const size_t Pe = U32(D, 0x3c);
  const uint16_t NSec = U16(D, Pe + 6), OptSize = U16(D, Pe + 20);
  const uint32_t ImageSize = U32(D, Pe + 24 + 56);
  auto* Image = static_cast<uint8_t*>(mmap(nullptr, ImageSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0));
  const uint64_t Base = reinterpret_cast<uint64_t>(Image);
  memcpy(Image, D.data(), std::min<size_t>(D.size(), 0x1000));
  for (int K = 0; K < NSec; ++K) {
    const size_t H = Pe + 24 + OptSize + 40 * K;
    const uint32_t VSize = U32(D, H + 8), VA = U32(D, H + 12), RawSize = U32(D, H + 16), Raw = U32(D, H + 20),
                   Chars = U32(D, H + 36);
    if (Raw < D.size()) {
      memcpy(Image + VA, &D[Raw], std::min<size_t>({RawSize, VSize ? VSize : RawSize, D.size() - Raw}));
    }
    Sections.push_back({Base + VA, VSize ? VSize : RawSize, (Chars & 0x20000000) != 0});
  }

  char* envp[] = {nullptr};
  FEX::Config::LoadConfig("", envp, FEX::ReadPortabilityInformation());
  FEXCore::Config::Set(FEXCore::Config::CONFIG_IS64BIT_MODE, "1");

  // the same pinning as FEXOfflineCompiler on macOS: the device's 64 hashed feature bits, ARM64EC process
  FEXCore::HostFeatures Features {};
  const uint64_t Bits = strtoull(Env, nullptr, 16);
  memcpy(&Features, &Bits, sizeof(Bits));
  Features.ProcessFeatures.HostType = FEXCore::HostFeatures::HostTypeEnum::Arm64ec;
  Features.ProcessFeatures.Is64BitMode = 1;
  Features.ProcessFeatures.SupportsSVE128 = 0;
  Features.ProcessFeatures.SupportsSVE256 = 0;

  // FEX's code buffer is MAP_JIT memory, writable only by a thread that asks (as FEXOfflineCompiler does)
  pthread_jit_write_protect_np(0);
  auto CTX = FEXCore::Context::Context::CreateNewContext(Features);
  ImageSyscallHandler Syscalls;
  auto Signals = FEX::DummyHandlers::CreateSignalDelegator();
  CTX->SetSignalDelegator(Signals.get());
  CTX->SetSyscallHandler(&Syscalls);
  if (!CTX->InitCore()) {
    fprintf(stderr, "fexcheck: FEX InitCore failed\n");
    return 1;
  }
  auto Thread = CTX->CreateThread();
  auto& State = Thread->CurrentFrame->State;
  State.segment_arrays[FEXCore::Core::CPUState::SEGMENT_ARRAY_INDEX_GDT] = &gdt[0];
  State.segment_arrays[FEXCore::Core::CPUState::SEGMENT_ARRAY_INDEX_LDT] = &gdt[0];
  State.cs_idx = FEXCore::Core::CPUState::DEFAULT_USER_CS << 3;
  auto GDT = FEXCore::Core::CPUState::GetSegmentFromIndex(State, State.cs_idx);
  FEXCore::Core::CPUState::SetGDTBase(GDT, 0);
  FEXCore::Core::CPUState::SetGDTLimit(GDT, 0xFFFFFU);
  GDT->L = 1;
  GDT->D = 0;
  State.cs_cached = FEXCore::Core::CPUState::CalculateGDTBase(*GDT);

  using Status = FEXCore::Frontend::Decoder::DecodedBlockStatus;
  auto Name = [](Status S) {
    switch (S) {
    case Status::INVALID_INST: return "invalid";
    case Status::NOEXEC_INST: return "noexec";
    case Status::PARTIAL_DECODE_INST: return "partial";
    case Status::BAD_RELOCATION: return "bad-relocation";
    case Status::UNIMPLEMENTED_INST: return "unimplemented";
    case Status::SUCCESS: return "ok";
    default: return "breakpoint";
    }
  };

  FEXCore::Frontend::Decoder Dec(Thread);
  std::string Line;
  uint64_t Checked = 0, Rejected = 0;
  while (std::getline(std::cin, Line)) {
    if (Line.empty()) {
      continue;
    }
    const uint64_t Rva = std::stoull(Line, nullptr, 16);
    if (Rva >= ImageSize) {
      printf("%#llx outside\n", (unsigned long long)Rva);
      continue;
    }
    const uint64_t PC = Base + Rva;
    Dec.SetupDecodeInstructionsAtEntry(Thread, PC, 1);
    Dec.DecodeLoop(reinterpret_cast<const uint8_t*>(PC));
    const auto* Info = Dec.GetDecodedBlockInfo();
    Status S = Info->Blocks.empty() ? Status::INVALID_INST : Info->Blocks.front().BlockStatus;
    Dec.DelayedDisownBuffer();
    ++Checked;
    if (S != Status::SUCCESS) {
      ++Rejected;
      printf("%#llx %s\n", (unsigned long long)Rva, Name(S));
    }
  }
  fprintf(stderr, "fexcheck: %llu instructions, %llu rejected\n", (unsigned long long)Checked, (unsigned long long)Rejected);
  return 0;
}
