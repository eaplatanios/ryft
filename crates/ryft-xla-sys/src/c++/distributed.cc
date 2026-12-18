#include "distributed.h"

#include <cstring>
#include <memory>
#include <string>

#include "xla/tsl/platform/grpc_credentials.h"

namespace {

// Releases a value that a key-value lookup returned to its caller.
void DeleteValue(const char *value) { delete[] value; }

}  // namespace

const PJRT_Error *PJRT_Distributed_Runtime_Service_New(PJRT_Distributed_Runtime_Service_New_Args *args) {
  xla::CoordinationServiceImpl::Options options;
  options.num_nodes = args->num_nodes;
  options.heartbeat_timeout = absl::Seconds(args->heartbeat_timeout);
  options.cluster_register_timeout = absl::Seconds(args->cluster_register_timeout);
  options.shutdown_timeout = absl::Seconds(args->shutdown_timeout);
  PJRT_ASSIGN_OR_RETURN(
      std::unique_ptr<xla::DistributedRuntimeService> service,
      GetDistributedRuntimeService(std::string(args->address), options));
  args->service = service.release();
  return nullptr;
}

void PJRT_Distributed_Runtime_Service_Shutdown(PJRT_Distributed_Runtime_Service_Shutdown_Args *args) {
  args->service->Shutdown();
}

void PJRT_Distributed_Runtime_Service_Destroy(PJRT_Distributed_Runtime_Service_Destroy_Args *args) {
  delete args->service;
}

const PJRT_Error *PJRT_Distributed_Runtime_Client_New(PJRT_Distributed_Runtime_Client_New_Args *args) {
  xla::DistributedRuntimeClient::Options options;
  options.node_id = args->node_id;
  options.rpc_timeout = absl::Seconds(args->rpc_timeout);
  options.init_timeout = absl::Seconds(args->init_timeout);
  options.shutdown_timeout = absl::Seconds(args->shutdown_timeout);
  options.heartbeat_timeout = absl::Seconds(args->heartbeat_timeout);
  options.missed_heartbeat_callback =
      [user_arg = args->missed_heartbeat_callback_user_arg,
       callback = args->missed_heartbeat_callback](absl::Status status) {
        PJRT_Error *error = pjrt::StatusToPjRtError(std::move(status));
        callback(error, user_arg);
      };
  options.shutdown_on_destruction = args->shutdown_on_destruction;
  options.recoverable = args->recoverable;
  auto channel = xla::GetDistributedRuntimeClientChannel(
      std::string(args->address), tsl::GetClientCredentials(false), args->use_compression);
  args->client = GetDistributedRuntimeClient(channel, options).release();
  return nullptr;
}

PJRT_Error *PJRT_Distributed_Runtime_Client_Connect(PJRT_Distributed_Runtime_Client_Connect_Args *args) {
  return pjrt::StatusToPjRtError(args->client->Connect());
}

PJRT_Error *PJRT_Distributed_Runtime_Client_Blocking_Key_Value_Get(
    PJRT_Distributed_Runtime_Client_Blocking_Key_Value_Get_Args *args) {
  PJRT_ASSIGN_OR_RETURN(
      auto _value,
      args->client->BlockingKeyValueGet(std::string(args->key), absl::Seconds(args->timeout)));
  char *value = new char[_value.size() + 1];
  std::strcpy(value, _value.c_str());
  args->value = value;
  args->value_deleter = DeleteValue;
  return nullptr;
}

PJRT_Error *PJRT_Distributed_Runtime_Client_Key_Value_Try_Get(
    PJRT_Distributed_Runtime_Client_Key_Value_Try_Get_Args *args) {
  PJRT_ASSIGN_OR_RETURN(auto _value, args->client->KeyValueTryGet(std::string(args->key)));
  char *value = new char[_value.size() + 1];
  std::strcpy(value, _value.c_str());
  args->value = value;
  args->value_deleter = DeleteValue;
  return nullptr;
}

PJRT_Error *PJRT_Distributed_Runtime_Client_Key_Value_Set(
    PJRT_Distributed_Runtime_Client_Key_Value_Set_Args *args) {
  return pjrt::StatusToPjRtError(args->client->KeyValueSet(std::string(args->key), std::string(args->value)));
}

PJRT_Error *PJRT_Distributed_Runtime_Client_Key_Value_Increment(
    PJRT_Distributed_Runtime_Client_Key_Value_Increment_Args *args) {
  PJRT_ASSIGN_OR_RETURN(args->value, args->client->KeyValueIncrement(args->key, args->increment));
  return nullptr;
}

PJRT_Error *PJRT_Distributed_Runtime_Client_Key_Value_Delete(
    PJRT_Distributed_Runtime_Client_Key_Value_Delete_Args *args) {
  return pjrt::StatusToPjRtError(args->client->KeyValueDelete(args->key));
}

PJRT_Error *PJRT_Distributed_Runtime_Client_Shutdown(PJRT_Distributed_Runtime_Client_Shutdown_Args *args) {
  return pjrt::StatusToPjRtError(args->client->Shutdown());
}

void PJRT_Distributed_Runtime_Client_Destroy(PJRT_Distributed_Runtime_Client_Destroy_Args *args) {
  delete args->client;
}
