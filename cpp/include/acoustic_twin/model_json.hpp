#pragma once
// Minimal JSON serialisation for AcousticModel (own format; parser reads
// back what the writer emits, plus hand-edited numbers).
#include <string>
#include "acoustic_twin/model.hpp"
namespace acoustic_twin {
std::string model_to_json(const AcousticModel& m);
bool model_from_json(const std::string& text,AcousticModel& out,std::string& error);
} // namespace acoustic_twin
