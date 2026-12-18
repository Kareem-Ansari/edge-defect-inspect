// Tiny command-line helper: finds "--name value" pairs and "--flag" switches.
#pragma once
#include <string>
#include <vector>

class Args {
public:
    Args(int argc, char** argv) : items_(argv + 1, argv + argc) {}

    // Words that are not options or option values, in order.
    std::vector<std::string> positional() const {
        std::vector<std::string> out;
        for (size_t i = 0; i < items_.size(); ++i) {
            if (items_[i].rfind("--", 0) == 0) {
                if (i + 1 < items_.size() && items_[i + 1].rfind("--", 0) != 0) ++i;  // skip its value
            } else {
                out.push_back(items_[i]);
            }
        }
        return out;
    }

    std::string get(const std::string& name, const std::string& fallback) const {
        for (size_t i = 0; i + 1 < items_.size(); ++i)
            if (items_[i] == "--" + name) return items_[i + 1];
        return fallback;
    }
    double number(const std::string& name, double fallback) const {
        const std::string v = get(name, "");
        return v.empty() ? fallback : std::stod(v);
    }

private:
    std::vector<std::string> items_;
};
