/* Model-free test for the opt-in drafter device promotion switch. The
 * promotion itself needs a model and a device; this pins the switch that
 * decides whether it runs, so an unset value keeps the host map. */

#include <stdio.h>
#include <stdlib.h>

#include "../ds4_gemma4_knobs.h"

static int check(const char *value, int want) {
    if (value) {
        setenv("DS4_GEMMA4_DRAFTER_DEVICE", value, 1);
    } else {
        unsetenv("DS4_GEMMA4_DRAFTER_DEVICE");
    }
    const int got = ds4_gemma4_knob_drafter_device();
    if (got != want) {
        fprintf(stderr, "value %s: got %d want %d\n",
                value ? value : "(unset)", got, want);
        return 1;
    }
    return 0;
}

int main(void) {
    if (check(NULL, 0)) { return 1; }
    if (check("0", 0)) { return 2; }
    if (check("false", 0)) { return 3; }
    if (check("1", 1)) { return 4; }
    if (check("true", 1)) { return 5; }
    if (check("on", 1)) { return 6; }
    return 0;
}
