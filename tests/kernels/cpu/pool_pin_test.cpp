// tests/kernels/cpu/pool_pin_test.cpp - the expert pool pins one worker per physical core (pool.cpp's constructor):
// every worker thread ends up on a single logical CPU, and the set of those CPUs is the first min(workers, cores)
// of detect_cpu_topology(true)'s worker_cores - one per physical core, the host's core (the first) left out.
//
//     build/pool_pin_test [workers]
//
// The masks come from platform::thread_single_cpu_sets() (which reads /proc/self/task on Linux): the pool
// exposes no thread handles, and the check is the effect the pinning exists for - no two workers on one core's
// SMT siblings while another listed core idles.  BASALT_POOL_NOPIN=1 must leave every thread unpinned (the whole
// process keeps its start-up mask).  Runs on a CPU without AVX2 too: pinning is about placement, not about the
// kernels the workers would run.
#include "basalt/kernels/cpu/pool.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/platform/cpu.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <set>
#include <string>
#include <vector>

namespace cpu = basalt::kernels::cpu;
namespace platform = basalt::platform;

namespace {

// The env knob is POSIX setenv on x86-64 and _putenv_s on MSVC; empty value removes it.
// BASALT_TEST_MSVC_ENV comes from cmake (tests_prefill_cpu.cmake), not from a platform macro: the boundary
// check counts raw platform macros in test files.
void set_pool_nopin(const char* value) {
#if defined(BASALT_TEST_MSVC_ENV)
    _putenv_s("BASALT_POOL_NOPIN", value ? value : "");
#else
    if (value) setenv("BASALT_POOL_NOPIN", value, 1);
    else unsetenv("BASALT_POOL_NOPIN");
#endif
}

}  // namespace

int main(int argc, char** argv) {
#if defined(BASALT_TEST_MSVC_ENV)
    // Windows: the pool's pinning backend and the per-thread CPU mask reader are not implemented there
    std::printf("pool_pin_test SKIPPED: no per-thread CPU mask reader on this platform\n");
    return 77;
#endif
    const int n = argc > 1 ? std::atoi(argv[1]) : 4;
    if (n < 1 || n > 64) {
        std::printf("usage: pool_pin_test [workers 1..64]\n");
        return 2;
    }
    const platform::CpuTopology topo = platform::detect_cpu_topology(true, cpu::PoolAffinity::All);
    if (topo.worker_cores.empty()) {
        std::printf("pool_pin_test SKIPPED: no CPU topology to pin to\n");
        return 77;
    }
    std::printf("topology: host core %d, %zu worker cores\n", topo.host_core, topo.worker_cores.size());

    {   // BASALT_POOL_NOPIN=1: nothing is pinned, every thread keeps the start-up mask
        set_pool_nopin("1");
        cpu::ExpertPool pool(n, cpu::PoolAffinity::All);
        (void) pool;
        const std::set<std::string> pins = platform::thread_single_cpu_sets();
        if (!pins.empty()) {
            std::printf("FAIL: BASALT_POOL_NOPIN=1 still pinned %zu thread(s)\n", pins.size());
            return 1;
        }
        std::printf("ok: BASALT_POOL_NOPIN=1 leaves every thread unpinned\n");
    }
    {   // the default: min(n, cores) workers on single CPUs, exactly the first min(n, cores) of worker_cores
        set_pool_nopin(nullptr);
        cpu::ExpertPool pool(n, cpu::PoolAffinity::All);
        std::set<std::string> want;
        const size_t m = (std::min)((size_t) n, topo.worker_cores.size());
        for (size_t i = 0; i < m; ++i) want.insert(std::to_string(topo.worker_cores[i]));
        const std::set<std::string> got = platform::thread_single_cpu_sets();
        // The test's own threads (none here) and any other unpinned thread never enter `got` (single CPUs only),
        // so equality is the claim: every pinned thread is a wanted core, and every wanted core has one.
        if (got != want) {
            std::printf("FAIL: pinned CPUs {%s} != worker_cores prefix {%s}\n",
                        [&] { std::string s; for (const auto& g : got) { s += g + " "; } return s; }().c_str(),
                        [&] { std::string s; for (const auto& w : want) { s += w + " "; } return s; }().c_str());
            return 1;
        }
        std::printf("ok: %zu workers pinned one per physical core (CPUs %s)\n", m,
                    [&] { std::string s; for (const auto& w : want) { s += w + " "; } return s; }().c_str());
    }
    {   // Smt (--pool-affinity smt): the worker list is every logical processor but the host core's siblings -
        // every one-per-core CPU plus its siblings, no duplicates.  On a machine without SMT the two lists are
        // equal and the check still holds.  A pool built under Smt pins to this list's prefix like always.
        const platform::CpuTopology smt = platform::detect_cpu_topology(true, cpu::PoolAffinity::Smt);
        std::set<int> smt_set(smt.worker_cores.begin(), smt.worker_cores.end());
        if (smt_set.size() != smt.worker_cores.size()) {
            std::printf("FAIL: the Smt worker list has duplicates (%zu entries, %zu distinct)\n",
                        smt.worker_cores.size(), smt_set.size());
            return 1;
        }
        for (int c : topo.worker_cores)
            if (!smt_set.count(c)) {
                std::printf("FAIL: the Smt list is missing a one-per-core CPU %d\n", c);
                return 1;
            }
        if (smt.host_core >= 0 && smt_set.count(smt.host_core)) {
            std::printf("FAIL: the Smt list contains the host core %d\n", smt.host_core);
            return 1;
        }
        if (smt.worker_cores.size() > topo.worker_cores.size())
            std::printf("note: Smt adds %zu SMT siblings to the %zu one-per-core CPUs\n",
                        smt.worker_cores.size() - topo.worker_cores.size(), topo.worker_cores.size());
        const int sn = (std::min)((int) smt.worker_cores.size(), 4);
        cpu::ExpertPool spool(sn, cpu::PoolAffinity::Smt);
        (void) spool;
        std::set<std::string> swant;
        for (int i = 0; i < sn; ++i) swant.insert(std::to_string(smt.worker_cores[(size_t) i]));
        const std::set<std::string> sgot = platform::thread_single_cpu_sets();
        if (sgot != swant) {
            std::printf("FAIL: Smt pool pinned {%zu threads} != its worker_cores prefix\n", sgot.size());
            return 1;
        }
        std::printf("ok: Smt list is one-per-core plus siblings, and the Smt pool pins to it (%d workers)\n", sn);
    }
    std::printf("pool_pin_test: all checks passed\n");
    return 0;
}
