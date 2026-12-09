#pragma once

// Shared CLI and execution logic; workload entries only choose format defaults.
int runInferenceDemo(int argc, char** argv, const char* program, const char* input_format);
