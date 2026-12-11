#include <gtest/gtest.h>
#include <limits>

#include "revo2_hands.hpp"
#include "input_interface/zmq_packed_message_subscriber.hpp"

TEST(Revo2Trigger, RequiresReleaseBeforeFirstPress) {
    Revo2Trigger trigger;
    EXPECT_FALSE(trigger.update(1.0, 10.0));
    EXPECT_FALSE(trigger.update(0.04, 10.1));
    EXPECT_FALSE(trigger.update(0.03, 10.2));
    EXPECT_FALSE(trigger.update(0.05, 10.3));
    const auto thumb = trigger.update(0.06, 10.4);
    ASSERT_TRUE(thumb);
    EXPECT_EQ(*thumb, (Revo2Trigger::Pose{0, 1, 0, 0, 0, 0}));
}

TEST(Revo2Trigger, WaitsForThumbThenTracksAnalogPressure) {
    Revo2Trigger trigger;
    trigger.update(0.0, 10.0);
    trigger.update(1.0, 10.1);
    EXPECT_FALSE(trigger.update(1.0, 10.79));
    const auto half = trigger.update(0.53, 10.81);
    ASSERT_TRUE(half);
    EXPECT_FLOAT_EQ((*half)[0], 0.433f * 0.5f);
    EXPECT_FLOAT_EQ((*half)[1], 1.0f);
    EXPECT_FLOAT_EQ((*half)[2], 0.334f * 0.5f);
    EXPECT_FALSE(trigger.update(1.0, 10.83)); // 50 ms rate limit
    const auto full = trigger.update(1.0, 10.87);
    ASSERT_TRUE(full);
    EXPECT_EQ(*full, (Revo2Trigger::Pose{0.433f, 1, 0.334f, 0.347f, 0.359f, 0.309f}));
    EXPECT_FALSE(trigger.update(1.0, 11.0)); // unchanged levels are not resent
    const auto lower = trigger.update(0.295, 11.1);
    ASSERT_TRUE(lower);
    EXPECT_FLOAT_EQ((*lower)[3], 0.347f * 0.25f);
    EXPECT_EQ(trigger.update(0.03, 11.11), (Revo2Trigger::Pose{}));
}

TEST(Revo2Trigger, ReleaseDuringThumbWaitAndIndependentHands) {
    Revo2Trigger left, right;
    left.update(0.0, 10.0);
    left.update(0.5, 10.1);
    EXPECT_EQ(left.update(0.0, 10.11), (Revo2Trigger::Pose{}));
    EXPECT_FALSE(right.update(0.5, 10.11));
    EXPECT_TRUE(left.update(0.5, 10.2));
    EXPECT_FALSE(left.update(0.5, 10.5));
    left = Revo2Trigger{}; // lost input: release is required again
    EXPECT_FALSE(left.update(1.0, 12.0));
    EXPECT_FALSE(left.update(0.0, 12.1));
    EXPECT_TRUE(left.update(1.0, 12.2));
}

TEST(Revo2Trigger, IgnoresInvalidValuesAndQuantizesToOnePercent) {
    Revo2Trigger trigger;
    for (double value : {-1.0, 1.1, std::numeric_limits<double>::quiet_NaN(),
                         std::numeric_limits<double>::infinity()}) {
        EXPECT_FALSE(trigger.update(value, 10.0));
    }
    EXPECT_FALSE(trigger.update(1.0, 10.1));
    trigger.update(0.0, 10.2);
    trigger.update(0.5, 10.3);
    const auto pose = trigger.update(0.531, 11.1);
    ASSERT_TRUE(pose);
    EXPECT_FLOAT_EQ((*pose)[0], 0.433f * 0.5f);
    EXPECT_FALSE(trigger.update(0.532, 11.2));
    EXPECT_FALSE(trigger.update(std::numeric_limits<double>::quiet_NaN(), 11.3));
    EXPECT_EQ(trigger.update(0.0, 11.4), (Revo2Trigger::Pose{}));
}

TEST(Revo2Wire, AcceptsSingleTriggerAndByteSwappedPayload) {
    ZMQPackedMessageSubscriber::FieldInfo field{"left_hand_joints", "f32", {1}};
    float f = 0.375f;
    auto decoded = decode_hand_trigger(field, &f, sizeof(f), false);
    ASSERT_TRUE(decoded);
    EXPECT_DOUBLE_EQ((*decoded)[0], 0.375);
    field.dtype = "f64";
    field.shape = {1, 1};
    double d = byte_swap(0.625);
    decoded = decode_hand_trigger(field, &d, sizeof(d), true);
    ASSERT_TRUE(decoded);
    EXPECT_DOUBLE_EQ((*decoded)[0], 0.625);
}

TEST(Revo2Wire, RejectsOldJointArraysAndMalformedPayloads) {
    ZMQPackedMessageSubscriber::FieldInfo field{"right_hand_joints", "f32", {7}};
    float value = 0.5f;
    EXPECT_FALSE(decode_hand_trigger(field, &value, sizeof(value), false));
    field.shape = {1};
    EXPECT_FALSE(decode_hand_trigger(field, &value, sizeof(value) - 1, false));
    field.dtype = "i32";
    EXPECT_FALSE(decode_hand_trigger(field, &value, sizeof(value), false));
    field.dtype = "f64";
    EXPECT_FALSE(decode_hand_trigger(field, &value, sizeof(value), false));
}
