import pandapower as pp
import pandapower.networks as pn

# This builds a ready-made 14-bus electricity grid
net = pn.create_cigre_network_mv(with_der=False)

# Print the buses (connection points) so we can see it worked
print("Buses in the grid:")
print(net.bus)

print("\nLines (cables) in the grid:")
print(net.line)