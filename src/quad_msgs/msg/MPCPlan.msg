std_msgs/Header header
float32 dt
int32 n
int32 nx
int32 nu
float32[] x      # flattened (N+1)*nx
float32[] u      # flattened N*nu
float32[] k      # flattened N*nu*nx  (row-major: k, i_u, i_x)
