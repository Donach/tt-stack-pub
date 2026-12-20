{
  config,
  lib,
  pkgs,
  ...
}:

# NixOS module: the handoff link on the decode host.
#
# The TT host sends each handoff (KV cache and recurrent state, 1 to 9 GB per
# request burst) to the broker port of the decode host. Production uses a
# direct 40GbE cable between the two hosts (about 2.8 GB/s at the application
# level, MTU 1500). This module:
#   - opens the broker port on the link interface, for the TT host address only;
#   - optionally opens it on more interfaces, each for one source address
#     (for example a LAN path when the direct link is down);
#   - raises the socket buffer limits;
#   - optionally gives the link interface a static address and an MTU.
# It does not configure the NIC itself.

with lib;

let
  cfg = config.services.tt-stack-pub.pd-link;

  sources = [
    {
      inherit (cfg) interface;
      address = cfg.peerAddress;
    }
  ]
  ++ cfg.extraSources;

  nftRules = concatMapStrings (
    s:
    concatMapStrings (p: ''
      iifname "${s.interface}" ip saddr ${s.address} tcp dport ${toString p} accept
    '') cfg.allowedTCPPorts
  ) sources;

  iptRules = concatMapStrings (
    s:
    concatMapStrings (p: ''
      iptables -A nixos-fw -i ${s.interface} -s ${s.address}/32 -p tcp --dport ${toString p} -j nixos-fw-accept
    '') cfg.allowedTCPPorts
  ) sources;
in
{
  options.services.tt-stack-pub.pd-link = {
    enable = mkEnableOption "the P/D handoff link on the decode host (firewall, socket buffers)";

    interface = mkOption {
      type = types.str;
      example = "enp129s0";
      description = "Interface that faces the TT host.";
    };

    peerAddress = mkOption {
      type = types.str;
      example = "192.0.2.1";
      description = "IPv4 address of the TT host on `interface`: the only source that can reach the opened ports.";
    };

    allowedTCPPorts = mkOption {
      type = types.listOf types.port;
      default = [ (config.services.tt-stack-pub.pd-decode.broker.port or 18731) ];
      defaultText = literalExpression "[ config.services.tt-stack-pub.pd-decode.broker.port ]";
      description = "Ports opened for `peerAddress` (the handoff broker).";
    };

    extraSources = mkOption {
      type = types.listOf (
        types.submodule {
          options = {
            interface = mkOption {
              type = types.str;
              description = "Interface.";
            };
            address = mkOption {
              type = types.str;
              description = "The only IPv4 source address accepted on this interface.";
            };
          };
        }
      );
      default = [ ];
      example = literalExpression ''[ { interface = "eno1"; address = "198.51.100.7"; } ]'';
      description = "More (interface, source address) pairs that can reach `allowedTCPPorts`, for example a LAN fallback path.";
    };

    address = mkOption {
      type = types.nullOr types.str;
      default = null;
      example = "192.0.2.2";
      description = "Static IPv4 address of this host on `interface`. Null: configure the address elsewhere.";
    };

    prefixLength = mkOption {
      type = types.ints.between 0 32;
      default = 24;
      description = "Prefix length of `address`.";
    };

    mtu = mkOption {
      type = types.nullOr types.ints.positive;
      default = null;
      example = 9000;
      description = "MTU of `interface`. Null leaves it unchanged (production: 1500). Both ends must use the same value.";
    };

    socketBufferBytes = mkOption {
      type = types.ints.positive;
      default = 268435456;
      description = "Maximum of net.core.{r,w}mem_max and of the tcp_{r,w}mem maximum (default 256 MiB).";
    };
  };

  config = mkIf cfg.enable {
    networking.firewall.extraCommands = mkIf (!config.networking.nftables.enable) iptRules;
    networking.firewall.extraInputRules = mkIf config.networking.nftables.enable nftRules;

    networking.interfaces.${cfg.interface} = mkIf (cfg.address != null || cfg.mtu != null) (mkMerge [
      (mkIf (cfg.address != null) {
        ipv4.addresses = [
          {
            inherit (cfg) address prefixLength;
          }
        ];
      })
      (mkIf (cfg.mtu != null) { mtu = cfg.mtu; })
    ]);

    boot.kernel.sysctl = {
      "net.core.rmem_max" = cfg.socketBufferBytes;
      "net.core.wmem_max" = cfg.socketBufferBytes;
      "net.ipv4.tcp_rmem" = "4096 131072 ${toString cfg.socketBufferBytes}";
      "net.ipv4.tcp_wmem" = "4096 65536 ${toString cfg.socketBufferBytes}";
      "net.core.netdev_max_backlog" = 250000;
    };
  };
}
