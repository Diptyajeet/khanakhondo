# Filming and labelling guide: Kolkata test set

**Goal:** at least 300 labelled frames from at least 8 roads, containing at least
100 potholes. With 100 potholes, measured recall is still only good to about
±10 points, so more is better.

## Before filming

- Film **only as a passenger**. Never while driving or riding.
- List the roads first and mark each **test** or **tune**. Test roads are never
  used for training or for choosing settings. Do not swap them later.
- A road belongs to one list only, including repeat trips and the other direction.

**Suggested Salt Lake roads.** Names are from OpenStreetMap; their condition has not
been checked. If a road turns out to be unsuitable, swap it before labelling and
before the model has seen any of it.

| Test | Tune |
|---|---|
| 2nd Avenue | 1st Avenue |
| 3rd Cross Road | 4th Avenue |
| 5th Cross Road | 2nd Cross Road |
| Broadway Road | 4th Cross Road |
| Ring Road (Sector V) | 7th Cross Road |
| One lane inside a block | Street Number 13 (Sector V) |
| | One lane inside a different block |

Test and tune roads cross each other. Leave out frames within about 50 m of those
crossings, so the same potholes do not appear in both lists.

## Filming

- Hold or mount the phone in landscape, facing forward, with the road filling the
  lower half of the frame. Clean the lens and windscreen.
- Use the normal 1x lens, 1080p, 30 fps. Do not use ultra-wide or digital zoom.
- Stay around 15 to 30 km/h where traffic allows. Faster causes blur.
- Record one clip per road. Turn location on, and log a GPS track if you can,
  since Stage 2 needs one.
- Start and stop at least 200 m from home.
- Name clips `road-name_direction_YYYY-MM-DD_01.mp4`.

**Cover all of these:** potholes (small, large, water-filled), shadows, repaired
patches, manholes and drains, speed breakers, wet roads, and undamaged roads.
Make about half the frames pothole-free, so false alarms can be measured.

## Choosing frames

Take frames about 10 m apart: at 30 km/h, one every 1.2 seconds. Skip traffic
stops. Do not pick only the clear ones, because blurred and awkward frames are
part of the real job.

## Labelling

Use CVAT or Label Studio on your own PC, one class named `pothole`, and export as
COCO. Draw a tight box around the visible hole, including its broken edge.

| What you see | Label it? |
|---|---|
| Hole with missing surface and visible depth | Yes |
| Water-filled hole with a visible broken edge | Yes |
| Two holes with intact road between them | Yes, two boxes |
| Holes that have joined together | Yes, one box |
| Puddle with no visible edge | No |
| Crack, flat patch, stain or shadow | No |
| Manhole, drain, speed breaker or joint | No |
| Too far away to be sure (under about 15 px wide) | No |

- Keep pothole-free frames in the export. They matter as much as the others.
- Note unsure frames in a list, and decide them all together at the end.
- After a day, relabel 30 frames without looking at the first labels. If they
  often disagree, tighten the rules before continuing.

## Privacy

Keep raw clips on your PC and out of the repo. Blur faces and number plates
before sharing any frame. Remove audio.

## What to hand over

One folder per road with its frames, the COCO export, and a list giving each
road's name, test or tune, date and weather.
