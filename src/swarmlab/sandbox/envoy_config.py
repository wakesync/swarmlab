"""Static v3 bootstrap. Protect /run/swarmlab with host-only permissions.

Network ext_authz is gRPC only. Wrap unmodified TLS bytes in a host-local
HTTP/2 CONNECT so the HTTP PEP can return a per-stream original_dst pin.
CONNECT has no :path, so use Lua httpCall with the same HTTP check contract.
"""

import json
from typing import Any

ROOT = "/run/swarmlab/"
PIN = "x-swarmlab-pinned-dst"
HEADERS = [PIN, "x-swarmlab-sandbox-id", "x-swarmlab-grant-id", "x-swarmlab-generation"]


def typed(kind: str, **fields: Any) -> dict[str, Any]:
    return {"@type": "type.googleapis.com/envoy.extensions." + kind, **fields}


def pipe(name: str) -> dict[str, Any]:
    return {"pipe": {"path": ROOT + name + ".sock"}}


def cluster(name: str) -> dict[str, Any]:
    return {
        "name": name,
        "type": "STATIC",
        "connect_timeout": "1s",
        "load_assignment": {
            "cluster_name": name,
            "endpoints": [{"lb_endpoints": [{"endpoint": {"address": pipe(name)}}]}],
        },
    }


def lua(code: str) -> dict[str, Any]:
    return {
        "name": "envoy.filters.http.lua",
        "typed_config": typed(
            "filters.http.lua.v3.Lua",
            default_source_code={
                "inline_string": "function envoy_on_request(h)\n" + code + "\nend"
            },
        ),
    }


CLEAN = """
local r=h:headers()
local remove={}
for k,v in pairs(r) do
 if k:match('^x%-swarmlab%-') or k:match('^x%-pep%-') or k=='x-envoy-original-dst-host' then table.insert(remove,k) end
end
for _,k in ipairs(remove) do r:remove(k) end
"""


def hcm(port: int) -> dict[str, Any]:
    tunnel = port in (19100, 19102)
    route: dict[str, Any] = {"cluster": "steward-bridge" if port == 19103 else "pinned"}
    cfg: dict[str, Any] = {}
    if tunnel:
        route.update(
            timeout="0s", upgrade_configs=[{"upgrade_type": "CONNECT", "connect_config": {}}]
        )
        cfg["upgrade_configs"] = [{"upgrade_type": "CONNECT"}]
        if port == 19100:
            cfg["http2_protocol_options"] = {"allow_connect": True}
        source = (
            'r:get("x-tunnel-source")'
            if port == 19100
            else 'h:streamInfo():downstreamDirectRemoteAddress():match("^([^:]+)")'
        )
        name = 'r:get("x-tunnel-sni")' if port == 19100 else 'r:get(":authority")'
        filters = [
            lua(
                CLEAN
                + f"""
if r:get(':method')~='CONNECT' then h:respond({{[':status']='403'}},'');return end
local a=h:httpCall('swarmlab-authz',{{[':method']='GET',[':path']='/',[':authority']='authz',
 ['x-pep-method']='{"GET" if port == 19100 else "CONNECT"}',['x-pep-listener']='{port}',
 ['x-pep-ip']={source},['x-pep-name']={name}}},'',2000)
if a[':status']~='200' or not a['{PIN}'] then h:respond({{[':status']='403'}},'');return end
r:replace('{PIN}',a['{PIN}'])
"""
            )
        ]
    else:
        params = {
            "x-pep-ip": "%DOWNSTREAM_DIRECT_REMOTE_ADDRESS_WITHOUT_PORT%",
            "x-pep-listener": str(port),
            "x-pep-name": "%REQ(:AUTHORITY)%",
            "x-pep-method": "%REQ(:METHOD)%",
        }
        auth = {
            "server_uri": {"uri": "http://authz", "cluster": "swarmlab-authz", "timeout": "2s"},
            "authorization_request": {
                "headers_to_add": [{"key": k, "value": v} for k, v in params.items()]
            },
            "authorization_response": {
                "allowed_upstream_headers": {"patterns": [{"exact": k} for k in HEADERS]}
            },
        }
        filters = [
            lua(
                CLEAN
                + "if r:get(':method')=='CONNECT' then h:respond({[':status']='403'},'');return end"
            ),
            {
                "name": "envoy.filters.http.ext_authz",
                "typed_config": typed(
                    "filters.http.ext_authz.v3.ExtAuthz",
                    http_service=auth,
                    failure_mode_allow=False,
                ),
            },
        ]
    filters.append(
        {
            "name": "envoy.filters.http.router",
            "typed_config": typed("filters.http.router.v3.Router"),
        }
    )
    match: dict[str, Any] = {"connect_matcher": {}} if tunnel else {"prefix": "/"}
    routes = {
        "name": "egress",
        "virtual_hosts": [
            {"name": "egress", "domains": ["*"], "routes": [{"match": match, "route": route}]}
        ],
    }
    return {
        "name": "envoy.filters.network.http_connection_manager",
        "typed_config": typed(
            "filters.network.http_connection_manager.v3.HttpConnectionManager",
            stat_prefix=f"pep{port}",
            route_config=routes,
            http_filters=filters,
            use_remote_address=True,
            **cfg,
        ),
    }


def bootstrap(explicit: bool = False) -> dict[str, Any]:
    clusters = [
        cluster("swarmlab-authz"),
        cluster("steward-bridge"),
        dict(cluster("tls-tunnel"), http2_protocol_options={}),
        {
            "name": "pinned",
            "type": "ORIGINAL_DST",
            "lb_policy": "CLUSTER_PROVIDED",
            "connect_timeout": "5s",
            "original_dst_lb_config": {"use_http_header": True, "http_header_name": PIN},
        },
    ]
    listeners: list[dict[str, Any]] = [
        {
            "name": "tls-tunnel",
            "address": pipe("tls-tunnel"),
            "filter_chains": [{"filters": [hcm(19100)]}],
        }
    ]
    for port in (19100, 19101, 19102, 19103):
        if port == 19102 and not explicit:
            continue
        chain: dict[str, Any] = {"filters": [hcm(port)]}
        entry: dict[str, Any] = {
            "name": f"egress{port}",
            "address": {"socket_address": {"address": "0.0.0.0", "port_value": port}},
            "filter_chains": [chain],
        }
        if port in (19100, 19103):
            entry["listener_filters"] = [
                {
                    "name": "envoy.filters.listener.tls_inspector",
                    "typed_config": typed("filters.listener.tls_inspector.v3.TlsInspector"),
                }
            ]
            chain["filter_chain_match"] = {"transport_protocol": "tls"}
        if port == 19100:
            tunnel = {
                "hostname": "tunnel.local:443",
                "headers_to_add": [
                    {
                        "header": {
                            "key": "x-tunnel-source",
                            "value": "%DOWNSTREAM_DIRECT_REMOTE_ADDRESS_WITHOUT_PORT%",
                        }
                    },
                    {"header": {"key": "x-tunnel-sni", "value": "%REQUESTED_SERVER_NAME%"}},
                ],
            }
            chain["filters"] = [
                {
                    "name": "envoy.filters.network.tcp_proxy",
                    "typed_config": typed(
                        "filters.network.tcp_proxy.v3.TcpProxy",
                        stat_prefix="tls",
                        cluster="tls-tunnel",
                        tunneling_config=tunnel,
                    ),
                }
            ]
        if port == 19103:
            chain["filter_chain_match"] = {
                "transport_protocol": "tls",
                "server_names": ["steward.internal"],
            }
            cert = {
                "certificate_chain": {"filename": ROOT + "internal-ca-chain.pem"},
                "private_key": {"filename": ROOT + "steward.key"},
            }
            chain["transport_socket"] = {
                "name": "envoy.transport_sockets.tls",
                "typed_config": typed(
                    "transport_sockets.tls.v3.DownstreamTlsContext",
                    common_tls_context={"tls_certificates": [cert]},
                ),
            }
        listeners.append(entry)
    return {"static_resources": {"clusters": clusters, "listeners": listeners}}


def generate(explicit: bool = False) -> str:
    return json.dumps(bootstrap(explicit), sort_keys=True, indent=2) + "\n"
