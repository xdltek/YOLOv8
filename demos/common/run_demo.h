#pragma once

enum class DemoMode { Rgb, I420, Both };

int run_demo(int argc, char** argv, DemoMode mode);
