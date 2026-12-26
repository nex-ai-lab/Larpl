#ifndef LARP_VIEW_HEAP_LAYOUT_INCLUDED
#define LARP_VIEW_HEAP_LAYOUT_INCLUDED

// Matches descriptor::host::title_end and its reserved single/staged regions
// for both 1,000,000-view (portable) and 2,097,152-view (wide) host heaps.
#ifndef LARP_VIEW_HEAP_SIZE
#define LARP_VIEW_HEAP_SIZE 1000000u
#endif
static const uint NULL_SLOT = LARP_VIEW_HEAP_SIZE - 1u;
static const uint TITLE_LIMIT = NULL_SLOT - 1u - (1u << 17u) - (1u << 18u);
static const uint VIEW_TITLE_LIMIT = TITLE_LIMIT;
static const uint HEAP_VIEW_SLOT = TITLE_LIMIT + 1u;

#endif
