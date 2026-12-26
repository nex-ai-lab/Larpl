# Larp More Better 0.8.1 for GTX 16 cards (unofficial)

This is Larp More Better v0.8.1 with one change: on a card below DXR tier 1.1 (GTX 1650, 1660,
1660 SUPER, 1660 Ti) indirect light is estimated from the picture instead of being left black or
wrong. On an RTX card or any other with DXR 1.1, light is made as in the official build.

It is an estimate, not ray tracing: reflections come from the screen only, light sources off the
screen count only through what was seen in the last seconds, and small rooms can look flatter than
on an RTX card.

## Install

FULL: extract into a new folder and start larp-launcher.exe.
UPDATE: extract over an official 0.8.1 folder, replacing bin\larp.exe.
On a Zen 5 CPU, also delete bin\larp-znver5.exe from the official folder: it has no fix.

The first start builds all shaders again. Let the counter at the top of the screen finish.
The launcher's updater replaces larp.exe with the official one, which has no fix.

## Is it on?

logs\play.log has "every ray of the title's misses", and, once you are in the game,
"a stand-in for the indirect light".

## Settings

In lmb.toml, next to the launcher, with the game and the launcher closed. Add the lines under the
`[overrides]` heading; if the file has none, add the heading at the end of the file:

    [overrides]
    LARP_AMBIENT = "1.0"
    LARP_AMBIENT_FLOOR = "0.05"

| Name                 | Default | What it does |
|----------------------|---------|--------------|
| LARP_AMBIENT         | 0.8     | Strength of the estimate. Rooms too dark: 1.0 to 1.3. 0 turns it off. |
| LARP_AMBIENT_FLOOR   | 0.03    | Least light in a room. Corners still black: 0.05 to 0.1. |
| LARP_AMBIENT_MOST    | 4       | How far the game's own light may exceed the estimate. People glow in the dark: 1. |
| LARP_AMBIENT_SKY     | 0       | Share of the outdoor light every point gets. Shaded streets too dark: 0.1. |
| LARP_AMBIENT_SHADE   | 1,0.6   | Darkening in corners: strength, radius in metres. |
| LARP_AMBIENT_AIR     | 1       | Haze in the air. Milky rooms: 0.5. |
| LARP_AMBIENT_AIR_ROOM| 0       | 1: stricter limit on haze in dark rooms. |
| LARP_RT_MISS         | 1       | 0: the behaviour of the official build on such a card. Builds shaders again. |

## Where it comes from

The estimate is from Darner (TrustNo1) by way of AURA v1.1.2 (nogueiraaaabb), and leaving out the
programs that shade ray hits is from AURA v1.1.6. All are GPL-3.0-or-later, as is this. Details are in
CREDITS.md in the source.
