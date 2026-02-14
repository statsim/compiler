#include <iostream>
#include <fstream>
#include <string>
#include <sstream>
#include "types.h"
#include "lexer.h"

static void usage(const char* prog) {
    std::cerr << "Usage: " << prog << " <file.sm> --target <backend> [--mode script|module]\n"
              << "Backends: tfpjs, stan, z3, pymc\n";
}

int main(int argc, char* argv[]) {
    if (argc < 4) {
        usage(argv[0]);
        return 1;
    }

    std::string filename, target, mode = "script";

    // Parse args
    for (int i = 1; i < argc; i++) {
        std::string arg = argv[i];
        if (arg == "--target" && i + 1 < argc) {
            target = argv[++i];
        } else if (arg == "--mode" && i + 1 < argc) {
            mode = argv[++i];
        } else if (filename.empty()) {
            filename = arg;
        }
    }

    if (filename.empty() || target.empty()) {
        usage(argv[0]);
        return 1;
    }

    // Read source file
    std::ifstream file(filename);
    if (!file) {
        std::cerr << "Error: cannot open " << filename << "\n";
        return 1;
    }
    std::stringstream buf;
    buf << file.rdbuf();
    std::string source = buf.str();

    try {
        auto blocks = statsim::parse(source);
        blocks = statsim::expand(blocks);

        if (mode == "module") {
            auto result = statsim::compile(blocks, {target, mode});
            std::cout << result.code;
        } else {
            auto output = statsim::compile(blocks, target);
            std::cout << output;
        }
    } catch (const statsim::ParseError& e) {
        std::cerr << filename << ":" << e.line << ":" << e.col << ": " << e.what() << "\n";
        return 1;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }

    return 0;
}
