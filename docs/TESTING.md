# What was tested, and what was not

## Tested (headless Chromium, in the build session)
- Page loads with no console errors and makes no network requests (checked by listening to every request).
- JavaScript inference matches the NumPy reference: largest probability difference 0.00004 on three test digits (weights are rounded to 4 decimals).
- Drawing with a mouse, live reading, Walk me through it (4 steps), Teach it plus Undo, Watch it learn (reaches about 90% on unseen digits in a few seconds at Turbo), engine switch, Why this answer, tally, Copy my labelled drawings (clipboard).
- Keyboard: Tab to the graph, arrow keys move between neurons, Enter pins one; announcements go to an `aria-live` region.
- Layouts at 1360, 820 and 390 px wide, light and dark; no horizontal page scroll at 390 px; reduced-motion mode runs without errors.
- Frame rate while drawing with the graph flowing: about 32 fps in headless software rendering (a real GPU browser will be higher). Animation stops about 5 seconds after the last stroke and pauses when the tab is hidden or the graph scrolls out of view.

## Not tested
- Firefox and Safari (the browsers could not be downloaded in the build environment).
- Real phones and touch screens, stylus pressure.
- Real people drawing. All accuracy figures are MNIST digits.
- Screen readers beyond the markup (labels, roles, live region).

## How to help
Draw digits in the page, press Yes or choose the digit you drew, then *Copy my labelled drawings*. The JSON holds each drawing as a 28×28 image with the label and both networks' answers. Score it with `training/stress.py` as a template.
