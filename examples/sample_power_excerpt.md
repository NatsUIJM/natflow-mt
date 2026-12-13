# 1.1 Grid Inertia and Frequency Regulation

In conventional alternating-current power grids, the rotating masses of synchronous generators store kinetic energy that naturally resists sudden changes in frequency. Whenever a large generating unit trips offline unexpectedly, an instantaneous mismatch arises between mechanical power input $P_m$ and electrical load demand $P_e$, causing the system frequency to decline according to the swing equation:

$$
\frac{2H}{\omega_s} \frac{d\omega}{dt} = P_m - P_e
$$

Primary frequency control responds within seconds through turbine governors that increase prime-mover output to arrest the drop, after which automatic generation control restores frequency to its nominal setpoint.

| Control Layer | Response Timescale | Primary Objective |
| --- | --- | --- |
| Inertial response | < 1 s | Limit initial rate of change of frequency (RoCoF) |
| Primary control | 1–30 s | Arrest frequency deviation via governor droop |
| Secondary control (AGC) | 30 s – 15 min | Restore nominal frequency and tie-line schedules |

![Frequency response stages after a generator outage](images/freq_response.png)

## 1.2 Impact of Inverter-Based Resources

As inverter-based renewable resources such as wind turbines and solar photovoltaics replace synchronous machines, overall system inertia decreases. Because power-electronic converters do not inherently provide rotational inertia unless specifically programmed to do so, frequency deviations can become faster and deeper following disturbances. Maintaining grid stability under high renewable penetration therefore requires combining fast frequency response from battery energy storage systems with grid-forming inverter controls and reserve sharing across interconnected regions.
