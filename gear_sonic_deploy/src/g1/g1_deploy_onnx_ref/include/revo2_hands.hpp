#ifndef REVO2_HANDS_HPP
#define REVO2_HANDS_HPP

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <string>

#include <unitree/idl/go2/MotorCmds_.hpp>
#include <unitree/idl/go2/MotorStates_.hpp>
#include <unitree/robot/channel/channel_factory.hpp>
#include <unitree/robot/channel/channel_publisher.hpp>
#include <unitree/robot/channel/channel_subscriber.hpp>

#include "utils.hpp"

#include "revo2_trigger.hpp"

// DDS bridge to brainco_hand_service. Call updateTrigger from the control thread
// and writeOnce from the existing writer thread. No separate FIFO process needed.
class Revo2Hands {
public:
    void initialize(const std::string& network_interface) {
        if (!network_interface.empty()) {
            unitree::robot::ChannelFactory::Instance()->Init(0, network_interface.c_str());
        }
        initializeHand(left_, "left");
        initializeHand(right_, "right");
    }

    void updateTrigger(bool is_left, double value, bool available) {
        auto& hand = is_left ? left_ : right_;
        const auto state = hand.state.GetDataWithTime();
        // Like revo2_keyboard's wait_for_connection: arm only while the service is ready.
        if (!available || !state.data || state.GetAgeMs() > 500.0 ||
            hand.send_failed.exchange(false)) {
            hand.trigger = Revo2Trigger{};
            hand.command.Clear();
            return;
        }
        const double now = std::chrono::duration<double>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
        const auto pose = hand.trigger.update(value, now);
        if (!pose) { return; }
        unitree_go::msg::dds_::MotorCmds_ command;
        command.cmds().resize(pose->size());
        for (size_t i = 0; i < pose->size(); ++i) {
            command.cmds()[i].q((*pose)[i]);
            command.cmds()[i].dq(1.0f);
        }
        hand.command.SetData(std::move(command));
    }

    void writeOnce() {
        for (auto* hand : {&left_, &right_}) {
            const auto command = hand->command.GetDataWithTime();
            if (!hand->publisher || !command.data || command.GetAgeMs() > 500.0 ||
                command.timestamp == hand->last_written) { continue; }
            if (!hand->publisher->Write(*command.data)) { hand->send_failed = true; }
            hand->last_written = command.timestamp;
        }
    }

    std::shared_ptr<const unitree_go::msg::dds_::MotorStates_> getState(bool is_left) const {
        const auto state = (is_left ? left_ : right_).state.GetDataWithTime();
        return state.GetAgeMs() <= 500.0 ? state.data : nullptr;
    }

    std::shared_ptr<const unitree_go::msg::dds_::MotorCmds_> getCommand(bool is_left) const {
        return (is_left ? left_ : right_).command.GetDataWithTime().data;
    }

private:
    struct Hand {
        Revo2Trigger trigger;
        DataBuffer<unitree_go::msg::dds_::MotorCmds_> command;
        DataBuffer<unitree_go::msg::dds_::MotorStates_> state;
        std::atomic<bool> send_failed{false};
        std::chrono::steady_clock::time_point last_written{};
        unitree::robot::ChannelPublisherPtr<unitree_go::msg::dds_::MotorCmds_> publisher;
        unitree::robot::ChannelSubscriberPtr<unitree_go::msg::dds_::MotorStates_> subscriber;
    };

    static void initializeHand(Hand& hand, const std::string& side) {
        const std::string topic = "rt/brainco/" + side;
        hand.publisher = std::make_shared<unitree::robot::ChannelPublisher<unitree_go::msg::dds_::MotorCmds_>>(topic + "/cmd");
        hand.subscriber = std::make_shared<unitree::robot::ChannelSubscriber<unitree_go::msg::dds_::MotorStates_>>(topic + "/state");
        hand.publisher->InitChannel();
        hand.subscriber->InitChannel([&hand](const void* message) {
            const auto& state = *static_cast<const unitree_go::msg::dds_::MotorStates_*>(message);
            if (state.states().size() != 6) { hand.state.Clear(); return; }
            for (const auto& motor : state.states()) {
                for (float value : {motor.q(), motor.dq(), motor.tau_est()}) {
                    if ((std::bit_cast<uint32_t>(value) & 0x7f800000U) == 0x7f800000U) {
                        hand.state.Clear(); return;
                    }
                }
                if (motor.q() < 0.0f || motor.q() > 1.0f) { hand.state.Clear(); return; }
            }
            hand.state.SetData(state);
        }, 1);
    }

    Hand left_;
    Hand right_;
};

#endif // REVO2_HANDS_HPP
