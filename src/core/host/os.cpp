#include "core/host/os.h"

#include "core/host/math.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <utility>

#include <fcntl.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#ifdef __APPLE__
#include <mach/mach.h>
#include <sys/sysctl.h>
#endif

namespace seppia::os {
namespace {

constexpr std::size_t k_hugepage_bytes = std::size_t{2} << 20;

std::size_t page_size_bytes() noexcept {
    static const std::size_t pg = [] {
        const long sz = ::sysconf(_SC_PAGESIZE);
        return sz > 0 ? static_cast<std::size_t>(sz) : std::size_t{4096};
    }();
    return pg;
}

std::size_t round_up_page(std::size_t bytes) noexcept {
    return math::align_up(bytes, page_size_bytes());
}

std::size_t ram_override_bytes() noexcept {
    const std::string raw = env_var("SEPPIA_HOST_RAM_MB");
    if (raw.empty()) return 0;
    char* end = nullptr;
    const long long mb = std::strtoll(raw.c_str(), &end, 10);
    if (end == raw.c_str() || *end != '\0' || mb <= 0) return 0;
    return static_cast<std::size_t>(mb) << 20;
}

#ifndef __APPLE__
struct ProcMemInfo {
    std::size_t total = 0;
    std::size_t available = 0;
};

ProcMemInfo read_proc_meminfo() noexcept {
    ProcMemInfo info;
    try {
        std::ifstream in("/proc/meminfo");
        for (std::string line; std::getline(in, line);) {
            if (line.rfind("MemTotal:", 0) == 0) {
                info.total = std::strtoull(line.c_str() + 9, nullptr, 10) * 1024ULL;
            } else if (line.rfind("MemAvailable:", 0) == 0) {
                info.available = std::strtoull(line.c_str() + 13, nullptr, 10) * 1024ULL;
            }
            if (info.total > 0 && info.available > 0) break;
        }
    } catch (...) {
    }
    return info;
}
#endif

}  // namespace

MappedFile::MappedFile(const std::filesystem::path& path) : path_(path) {
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        throw std::runtime_error(path.string() + ": cannot open: " + std::strerror(errno));
    }
    struct stat st {};
    if (::fstat(fd, &st) != 0) {
        const int err = errno;
        ::close(fd);
        throw std::runtime_error(path.string() + ": cannot stat: " + std::strerror(err));
    }
    if (!S_ISREG(st.st_mode)) {
        ::close(fd);
        throw std::runtime_error(path.string() + ": not a regular file");
    }
    size_ = static_cast<std::size_t>(st.st_size);
    if (size_ == 0) {
        ::close(fd);
        return;
    }
    void* view = ::mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd, 0);
    const int err = errno;
    ::close(fd);
    if (view == MAP_FAILED) {
        size_ = 0;
        throw std::runtime_error(path.string() + ": mmap failed: " + std::strerror(err));
    }
    data_ = static_cast<const std::byte*>(view);
}

MappedFile::~MappedFile() noexcept { close(); }

MappedFile::MappedFile(MappedFile&& other) noexcept
    : path_(std::move(other.path_)),
      data_(std::exchange(other.data_, nullptr)),
      size_(std::exchange(other.size_, 0)) {}

MappedFile& MappedFile::operator=(MappedFile&& other) noexcept {
    if (this != &other) {
        close();
        path_ = std::move(other.path_);
        data_ = std::exchange(other.data_, nullptr);
        size_ = std::exchange(other.size_, 0);
    }
    return *this;
}

void MappedFile::close() noexcept {
    if (data_ != nullptr) {
        ::munmap(const_cast<std::byte*>(data_), size_);
        data_ = nullptr;
    }
    size_ = 0;
}

void MappedFile::advise_sequential() const noexcept {
    if (data_ != nullptr && size_ > 0) {
        ::madvise(const_cast<std::byte*>(data_), size_, MADV_SEQUENTIAL);
    }
}

void MappedFile::advise_dontneed(std::size_t offset, std::size_t bytes) const noexcept {
    if (data_ == nullptr || size_ == 0 || offset >= size_) return;
    const std::size_t begin = round_up_page(offset);
    const std::size_t end = (bytes == 0 || bytes > size_ - offset) ? size_ : offset + bytes;
    if (begin < end) {
        ::madvise(const_cast<std::byte*>(data_) + begin, end - begin, MADV_DONTNEED);
    }
}

void MappedFile::advise_dontneed_range(const std::byte* ptr, std::size_t bytes) const noexcept {
    if (size_ == 0) return;
    if (ptr == nullptr) {
        advise_dontneed();
        return;
    }
    if (ptr < data_ || ptr >= data_ + size_) return;
    advise_dontneed(static_cast<std::size_t>(ptr - data_), bytes);
}

template <class Out>
Out read_stream(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) throw std::runtime_error(path.string() + ": cannot open");
    const std::streamoff sz = in.tellg();
    if (sz < 0) throw std::runtime_error(path.string() + ": cannot determine size");
    Out out(static_cast<std::size_t>(sz), typename Out::value_type{});
    in.seekg(0, std::ios::beg);
    if (sz > 0 && !in.read(reinterpret_cast<char*>(out.data()), sz)) {
        throw std::runtime_error(path.string() + ": read failed");
    }
    return out;
}

std::vector<std::byte> read_file(const std::filesystem::path& path) {
    return read_stream<std::vector<std::byte>>(path);
}

std::string read_text(const std::filesystem::path& path) { return read_stream<std::string>(path); }

void* alloc_hugepage(std::size_t bytes) {
    if (bytes == 0) throw std::invalid_argument("os::alloc_hugepage: size must be nonzero");
    const std::size_t mapped = round_up_page(bytes);
    const std::size_t span = mapped + k_hugepage_bytes;
    void* raw = ::mmap(nullptr, span, PROT_READ | PROT_WRITE,
                       MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (raw == MAP_FAILED) {
        throw std::runtime_error("os::alloc_hugepage: mmap failed for " + std::to_string(span) + " bytes");
    }
    const auto base = reinterpret_cast<std::uintptr_t>(raw);
    const auto start = (base + k_hugepage_bytes - 1) & ~(std::uintptr_t{k_hugepage_bytes} - 1);
    if (start > base) ::munmap(raw, start - base);
    if (base + span > start + mapped) {
        ::munmap(reinterpret_cast<void*>(start + mapped), (base + span) - (start + mapped));
    }
    void* ptr = reinterpret_cast<void*>(start);
#ifdef MADV_HUGEPAGE
    ::madvise(ptr, mapped, MADV_HUGEPAGE);
#endif
    return ptr;
}

void free_hugepage(void* ptr, std::size_t bytes) noexcept {
    if (ptr == nullptr || bytes == 0) return;
    ::munmap(ptr, round_up_page(bytes));
}

std::size_t ram_total_bytes() noexcept {
    if (const std::size_t over = ram_override_bytes(); over > 0) return over;
#ifdef __APPLE__
    uint64_t mem = 0;
    std::size_t len = sizeof(mem);
    if (::sysctlbyname("hw.memsize", &mem, &len, nullptr, 0) == 0) {
        return static_cast<std::size_t>(mem);
    }
    return 0;
#else
    return read_proc_meminfo().total;
#endif
}

std::size_t ram_available_bytes() noexcept {
    const std::size_t over = ram_override_bytes();
    std::size_t avail = 0;
#ifdef __APPLE__
    vm_size_t pg = 0;
    vm_statistics64_data_t vm{};
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    const mach_port_t host = mach_host_self();
    if (host_page_size(host, &pg) == KERN_SUCCESS &&
        host_statistics64(host, HOST_VM_INFO64, reinterpret_cast<host_info64_t>(&vm), &count) == KERN_SUCCESS) {
        const uint64_t pages = static_cast<uint64_t>(vm.free_count) +
                               static_cast<uint64_t>(vm.inactive_count) +
                               static_cast<uint64_t>(vm.speculative_count);
        avail = static_cast<std::size_t>(pages * static_cast<uint64_t>(pg));
    }
#else
    avail = read_proc_meminfo().available;
#endif
    if (over > 0) return avail > 0 ? std::min(avail, over) : over;
    return avail;
}

bool is_tty(int fd) noexcept { return fd >= 0 && ::isatty(fd) != 0; }

bool is_tty_stdout() noexcept { return is_tty(STDOUT_FILENO); }

std::string env_var(const char* name) {
    if (!name || !*name) return {};
    const char* val = std::getenv(name);
    return val ? std::string(val) : std::string{};
}

void set_env(const char* name, const char* value) {
    if (!name || !*name) return;
    if (value != nullptr) {
        ::setenv(name, value, 1);
    } else {
        ::unsetenv(name);
    }
}

void unset_env(const char* name) {
    if (!name || !*name) return;
    ::unsetenv(name);
}

uint64_t process_id() noexcept { return static_cast<uint64_t>(::getpid()); }

std::string hex_u64(uint64_t value) {
    char buf[17]{};
    std::snprintf(buf, sizeof(buf), "%016llx", static_cast<unsigned long long>(value));
    return std::string(buf, 16);
}

std::filesystem::path unique_temp_path(const std::filesystem::path& target) {
    static std::atomic<uint64_t> seq{0};
    const uint64_t tag = seq.fetch_add(1, std::memory_order_relaxed);
    return target.string() + ".tmp." + std::to_string(process_id()) + "." + std::to_string(tag);
}

}  // namespace seppia::os
