#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <optional>

// Same sequence as gear_sonic/scripts/revo2_trigger.py, independently per hand.
class Revo2Trigger {
public:
    using Pose = std::array<float, 6>;

    std::optional<Pose> update(double value, double now) {
        // Check the exponent explicitly: the deployment build uses -ffast-math.
        uint64_t bits;
        std::memcpy(&bits, &value, sizeof(bits));
        if ((bits & 0x7ff0000000000000ULL) ==
                0x7ff0000000000000ULL || value < 0.0 || value > 1.0) {
            return std::nullopt;
        }
        if (!armed_) {
            armed_ = value <= RELEASE;
            return std::nullopt;
        }
        if (!thumb_started_) {
            if (value >= START) {
                thumb_started_ = now;
                last_level_ = 0;
                return THUMB_POSE;
            }
            return std::nullopt;
        }
        if (value <= RELEASE) {
            thumb_started_.reset();
            last_level_ = -1;
            return Pose{};
        }
        if (now - *thumb_started_ < 0.7 || now - last_sent_ < 0.05) {
            return std::nullopt;
        }
        const double ratio = std::max(0.0, (value - START) / (1.0 - START));
        const int level = static_cast<int>(std::nearbyint(ratio * 100.0)) * 10;
        if (level == last_level_) { return std::nullopt; }
        Pose pose{};
        for (size_t i = 0; i < pose.size(); ++i) {
            pose[i] = THUMB_POSE[i] + (level / 1000.0f) * (GRASP_POSE[i] - THUMB_POSE[i]);
        }
        last_level_ = level;
        last_sent_ = now;
        return pose;
    }

private:
    static constexpr double START = 0.06;
    static constexpr double RELEASE = 0.03;
    // [thumb, thumb_aux, index, middle, ring, pinky], from revo2_keyboard.cpp.
    static constexpr Pose THUMB_POSE = {0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    static constexpr Pose GRASP_POSE = {0.433f, 1.0f, 0.334f, 0.347f, 0.359f, 0.309f};
    bool armed_ = false;
    std::optional<double> thumb_started_;
    int last_level_ = -1;
    double last_sent_ = 0.0;
};

