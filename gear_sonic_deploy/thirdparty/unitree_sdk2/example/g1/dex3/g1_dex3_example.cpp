// Revo2 trigger example. Kept at the existing example path.
// Usage: g1_dex3_example <network-interface> <left|right>
// Enter trigger values in [0,1]; first enter 0 to arm, then press and release.
#include <atomic>
#include <chrono>
#include <iostream>
#include <thread>
#include <unitree/idl/go2/MotorCmds_.hpp>
#include <unitree/idl/go2/MotorStates_.hpp>
#include <unitree/robot/channel/channel_factory.hpp>
#include <unitree/robot/channel/channel_publisher.hpp>
#include <unitree/robot/channel/channel_subscriber.hpp>
#include "../../../../../src/g1/g1_deploy_onnx_ref/include/revo2_trigger.hpp"

int main(int argc, char** argv) {
    if (argc != 3 || (std::string(argv[2]) != "left" && std::string(argv[2]) != "right")) {
        std::cerr << "Usage: " << argv[0] << " <interface> <left|right>\n";
        return 1;
    }
    using namespace unitree::robot;
    ChannelFactory::Instance()->Init(0, argv[1]);
    const std::string topic = std::string("rt/brainco/") + argv[2];
    ChannelPublisher<unitree_go::msg::dds_::MotorCmds_> publisher(topic + "/cmd");
    publisher.InitChannel();
    auto now = [] { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
    std::atomic<double> received{0}, input{-1};
    std::atomic<bool> running{true};
    ChannelSubscriber<unitree_go::msg::dds_::MotorStates_> subscriber(topic + "/state");
    subscriber.InitChannel([&](const void* data) {
        const auto& state = *static_cast<const unitree_go::msg::dds_::MotorStates_*>(data);
        if (state.states().size() == 6) received = now();
    }, 1);
    std::thread worker([&] {
        Revo2Trigger trigger;
        while (running) {
            const double value = input.load();
            if (now() - received > .5 || !std::isfinite(value) || value < 0 || value > 1) {
                trigger = Revo2Trigger{};
            } else if (const auto pose = trigger.update(value, now())) {
                unitree_go::msg::dds_::MotorCmds_ command;
                command.cmds().resize(6);
                for (size_t i = 0; i < 6; ++i) {
                    command.cmds()[i].q((*pose)[i]);
                    command.cmds()[i].dq(1.0f);
                }
                if (!publisher.Write(command)) trigger = Revo2Trigger{};
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
    });
    double value;
    while (std::cin >> value) input = value;
    running = false;
    worker.join();
}
