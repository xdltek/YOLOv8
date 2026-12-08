/** @file utils.hpp
 *
 * @brief Command-line and path helpers shared by demos.
 */
#pragma once

#include <cstdlib>
#include <string>
#include <vector>

//! Expand a leading '~' to the current HOME directory.
inline std::string expand_user_path(const std::string& path) {
    if (!path.empty() && path[0] == '~') {
        const char* home = std::getenv("HOME");
        if (home) {
            return home + path.substr(1);
        }
    }
    return path;
}

//! Split short options written as "-x=value" into "-x" and "value".
inline std::vector<std::string> preprocess_args(int argc, char* argv[]) {
    std::vector<std::string> args;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];

        // handle short argument with '='
        if (arg.size() > 2 && arg[0] == '-' && arg[1] != '-' && arg.find('=') != std::string::npos) {
            size_t pos = arg.find('=');
            std::string flag = arg.substr(0, pos);
            std::string value = arg.substr(pos + 1);

            args.push_back(flag);
            args.push_back(value);
        } else {
            args.push_back(arg);
        }
    }
    return args;
}


//! Build a getopt-compatible argv view from preprocessed argument strings.
inline void to_char_argument_vector(const std::vector<std::string>& preprocessed_arguments, char* original_argv[],
                             std::vector<const char*>& fixed_arguments) {
    fixed_arguments.clear();
    fixed_arguments.push_back(original_argv[0]); // Program name.
    for (auto& preprocessed_argument : preprocessed_arguments) {
        fixed_arguments.push_back(preprocessed_argument.data());
    }
}
