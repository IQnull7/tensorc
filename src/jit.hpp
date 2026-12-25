#pragma once

#include "graph.hpp"

#include <memory>
#include <string>
#include <vector>

namespace tensorc {

class JitEngine {
public:
    explicit JitEngine(const Graph& graph, bool optimize = true, bool fuse = true);
    ~JitEngine();

    JitEngine(const JitEngine&) = delete;
    JitEngine& operator=(const JitEngine&) = delete;
    JitEngine(JitEngine&&) noexcept;
    JitEngine& operator=(JitEngine&&) noexcept;

    const std::string& ir() const;
    void run(std::vector<std::vector<float>>& buffers) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace tensorc