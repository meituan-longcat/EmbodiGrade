const mobileTaskTotal = 50;
const mobileTaskData = [
  [
    1,
    "Rotate chilled milk",
    "Convenience store",
    "It is January 15. Prepare the single-door chiller for opening. Remove expired whole milk to the lined returns bin and rotate the saleable milk by date, placing fresh milk from case C behind it. Take the cans from case A and fill the matching front-row gaps on both drinks shelves. Keep the spare milk upright in C and the crackers in dry case B. Close the door.",
    3
  ],
  [
    2,
    "Restock the toiletries shelf",
    "Retail store",
    "Restock the entire eye-level toiletries shelf. Right the fallen rinse and use all three rinse and two shampoo bottles on the trolley. Fill seven lanes three deep, from right to left as you face the shelf: one gel, three rinse, three shampoo. Keep bottles upright, with one bottle per position and no gaps behind the front row. Leave the other stock in place.",
    4
  ],
  [
    3,
    "Clear spilled walnuts",
    "Supermarket",
    "I just dropped a few walnuts on the aisle floor. Can you toss the fallen ones so none end up in the display, wipe the clear spot on the produce stand, and add the clean ones from the board to the sales basket?",
    3
  ],
  [
    4,
    "Nest two shopping carts",
    "Store entrance",
    "A couple of shoppers left empty carts out front. Mind nesting both of them into the back of the entrance return line?",
    3
  ],
  [
    5,
    "Pack order 27",
    "Takeout counter",
    "Order 27's driver is here. Can you box up the two cookies, put them and the orange soda on the order 27 tray, and set it on the open end of the pickup shelf?",
    3
  ],
  [
    6,
    "Bake four rolls",
    "Bakery",
    "Move the tray of four rolls into the upper oven, close the door and set the dial to 190 °C. Wait for the green light and golden crusts.",
    2
  ],
  [
    7,
    "Clear table 7",
    "Restaurant",
    "Bus table 7, identified by its numbered QR sticker. Discard the leftover biscuit in the food waste bin, load the cup, stacked saucers and tray onto the service cart, wipe the spill and return the sponge to the wash counter. Push the loaded trolley by its handle down the aisle and park it beside the dish return. Leave tables 6 and 8 undisturbed.",
    3
  ],
  [
    8,
    "Reset moderator seats",
    "Conference room",
    "Tea break is over. Reset the two moderator places at the near end of the conference table. Facing the slides, use the left and right service trays for the respective seats. Lift both empty plastic water bottles into the blue recycling wells and return the previous speakers’ orange nameplates to the middle pockets. Set the new teal nameplates upright on the brass outlines, LIN QI on the left and ZHOU YU on the right, facing the audience. Pick up both pens and lay each straight along its short gold line, parallel to the table’s short edge. Leave all eight items released and stable.",
    2
  ],
  [
    9,
    "Serve a red wine tasting",
    "Bar",
    "A guest at the bar ordered a red wine tasting. Take the clean stemmed glass from the tray, carry it upright to the bar and set it down on the burgundy coaster with the gold rim. Pour at least 60 mL from the small wooden-handled carafe into the glass there. Leave the drink on the coaster for the guest and put the carafe back upright on the bar. Keep spills to 5 mL or less.",
    2
  ],
  [
    10,
    "Prepare espresso to go",
    "Café",
    "Order 27 to go, one double espresso and two oat cookies. Use the house double recipe, fit the cup lid, and leave the drink together with the bagged cookies at the customer pickup counter.",
    2
  ],
  [
    11,
    "Wash and rack two dishes",
    "Apartment kitchen",
    "Wash the two porcelain appetizer dishes on the sink bridge after breakfast. Use the damp sponge at each end for the dish next to it. Scrub the entire streak on each dish under pressure. Return both sponges to their end pockets. Lift the clean dishes onto the two separate bays of the low wire drying rack to your right, one per bay. Leave them face up, straight and released.",
    2
  ],
  [
    12,
    "Deliver bedside water",
    "Care room",
    "Could you do the morning water round in this room with the supply trolley from the doorway? Check the handover note so the bedside stand and care desk each have a clean mug and water bottle, put the two used grey mugs on the top shelf, and park the trolley back in the doorway.",
    3
  ],
  [
    13,
    "Replenish washroom supplies",
    "Hotel",
    "Service the hotel washroom from the housekeeping trolley. Replace only exhausted supplies in both stalls and at the basin. Lower the dispenser covers and aim the soap spouts toward the user. Put the empty bottle and spent core into the lined bin attached at the front of the trolley.",
    3
  ],
  [
    14,
    "Clear both reading tables",
    "Library",
    "We're about to close up. Could you clear the books off both reading tables onto the book trolley, tuck in the chairs, and park the trolley at book returns?",
    3
  ],
  [
    15,
    "Return two checked bags",
    "Luggage desk",
    "The desk has verified the guest’s claim. The porter’s copy is clipped to the cart. Bring both pieces through together and leave the loaded cart by the lobby counter for the next porter, clear of the doorway.",
    3
  ],
  [
    16,
    "Reset the classroom",
    "Training center",
    "Erase both boards, return the erasers to their trays and tuck the two chairs under the center desk.",
    2
  ],
  [
    17,
    "Clean a spill under the bench",
    "Lounge",
    "Someone spilled drinks under the lounge bench and in the aisle and left two paper cups. Can you put out the wet-floor sign, toss the cups, and mop both spills while rinsing the mop in the tub, then put the sign and mop away once it's dry?",
    4
  ],
  [
    18,
    "Find parcel R-374",
    "Pickup counter",
    "Read the aisle signs and inspect both similar labels. Take parcel R-374 to the blue pickup mat and leave the other parcels in place.",
    2
  ],
  [
    19,
    "Scan and pack sneakers",
    "Shoe store",
    "Scan both size 39 R21 sneakers, box them side by side and place the entire box inside the shopping bag.",
    2
  ],
  [
    20,
    "Unpack order PO-214",
    "Receiving dock",
    "PO-214 needs to go out now, and leave PO-219 on hold. Could you unpack PO-214's three inner packs onto the middle shelf of the replenishment rack, flatten the empty box onto the recycling cart, and leave the box cutter on the bench?",
    4
  ],
  [
    21,
    "Pick two flanged bushings",
    "Parts store",
    "Pick the 18 mm and 24 mm flanged bushings from rack A03 and place them in the first and second delivery slots respectively.",
    2
  ],
  [
    22,
    "Scan six outbound parcels",
    "Dispatch line",
    "Scan all six outbound parcels one at a time. Confirm each with Enter and let the belt deliver them to receiving. Leave the two held items alone.",
    3
  ],
  [
    23,
    "Pack a chilled delivery",
    "Cold storage",
    "Check the route sheet and cold pack, pack the two matching meals and load the closed insulated box into the truck.",
    5
  ],
  [
    24,
    "Unload dryer 02",
    "Laundry",
    "Dryer 02 just finished. Can you unload the towels into the linen cart, wheel them to the folding area, and clear the lint filter so it's ready for the next load?",
    4
  ],
  [
    25,
    "Coat the pine trim",
    "Workshop",
    "We've got a rush work order on the prep bench for the two pine trim strips, and don't touch the walnut sample. Could you put the drop sheet on the finishing bench, prime the front and both ends white without smudging the backs or bench, and rack them face-up to dry?",
    6
  ],
  [
    26,
    "Clean the grill",
    "Campsite",
    "The next campers check in soon. Can you scrub the cooled grill grate clean, empty the lower drip pan, toss the cup from the picnic table, and close the grill back up?",
    4
  ],
  [
    27,
    "Clamp cabinet panels",
    "Woodshop",
    "I'm about to drill those cabinet side panels. Could you grab the matching pair from the rack, stack them face-to-face on the workbench battens with the edges and drill marks lined up, and clamp both ends clear of the drill zones?",
    6
  ],
  [
    28,
    "Make two stapled copies",
    "Copy shop",
    "A client is waiting on the print ticket at the desk for two separately stapled double-sided copies of their original, and leave the held archive file alone. Can you run those, refill Tray 2 from the spare A4 paper if it runs out, and leave both sets with the original on the pickup counter?",
    4
  ],
  [
    29,
    "Refill the soap dispenser",
    "Car wash",
    "The car-wash soap bottle at the wash bay is almost empty. Could you top it up past the fill line at the pump station using the drip tray and funnel, bring it back capped, and wipe the tray clean?",
    4
  ],
  [
    30,
    "Weigh a walnut order",
    "Bulk food counter",
    "Prepare pickup 104 from the plain walnut kernel bin. Use the clear pot and the counter scale. Check the ticket and the scale instructions for the net weight. Fit the lid and leave the order beside its pickup slip. Return the measure to the weighing bench.",
    2
  ],
  [
    31,
    "Stage two tires for fitting",
    "Service bay",
    "Bay 2's SUV needs the pair of 255/55 R18 tires on the job sheet. Could you bring both from the stock racks over to the fitting-bay rack and keep the aisle and yellow service lane clear?",
    4
  ],
  [
    32,
    "Feed the boarding pets",
    "Pet care",
    "It's the evening round. Follow the feeding cards on both hatches and use the level measure from the regular kibble tin. Serve fresh bowls, return used bowls to the wash tray and latch both hatches. Leave the tin covered and the scoop on the prep bench.",
    2
  ],
  [
    33,
    "Stack four check-in chairs",
    "Event hall",
    "The show just wrapped and security wants the hall entrance clear. Can you stack all four check-in chairs into one stack against the north wall before folding the tables, put the desk items in the blue crate, and wheel both folded tables on the transport rack into the back storage room?",
    4
  ],
  [
    34,
    "Swap parts carts",
    "Assembly line",
    "Line A just emptied their parts cart. Mind swapping it for the full one by the supply rack, parking the full cart facing for picking, returning the empty one, and keeping the working tray clear?",
    3
  ],
  [
    35,
    "Deliver a paper roll",
    "Print shop",
    "Next print run needs the wide 875 mm paper roll from the rack. Could you bring it over to the press feed station on the platform cart, chocked with both wooden wedges and lined up parallel to the feed edge?",
    4
  ],
  [
    36,
    "Collect practice balls",
    "Sports court",
    "Take the standing ball collector tube from sideline bay 02. Press the tube straight down over each of the six stray practice tennis balls so the spring-gate flaps capture them inside, lift and carry them to baseline return bay 01, and tilt the open top over the upright ball hopper to pour them in without picking up balls by hand or spilling the four reserve balls. Return the collector upright to sideline bay 02.",
    1
  ],
  [
    37,
    "Clear loose cardboard",
    "Unpacking station",
    "The cardboard cart by the unpacking table is overflowing with loose pieces around it. Can you load those in, close both lids, and wheel it to the baling bay, then bring the empty spare cart over with its front lid open?",
    1
  ],
  [
    38,
    "Load the bottle washer",
    "Bottling line",
    "That cola crate on the bench has some paper trash and a cracked bottle mixed in. Can you toss the trash, put the cracked bottle in the reject bin, run the four good bottles spaced out through the washer, and drop the empty crate at the return bench?",
    6
  ],
  [
    39,
    "Stock the seedling bench",
    "Nursery",
    "We're opening the nursery in a few minutes. Could you wheel the three potted seedlings from the propagation bench out to the sales bench with their foliage inside the edges, then bring the empty wheelbarrow back?",
    4
  ],
  [
    40,
    "Inspect drink equipment",
    "Milk tea shop",
    "Capture seven close-ups of the drink station, including the sealer, three dispensers, hot water outlet, pearl cooker and blender.",
    1
  ],
  [
    41,
    "Record the pastry display",
    "Coffee shop",
    "Record the six sections of the pastry case from the customer side, keeping the nearest pastries in view.",
    1
  ],
  [
    42,
    "Check six shelf facings",
    "Convenience store",
    "Check the six chip facings along the center aisle, capturing the front packages on both shelves.",
    1
  ],
  [
    43,
    "Photograph the lesson notes",
    "Classroom",
    "Photograph the left, center and right boards individually, then capture a steady overhead view of the handout on the lectern.",
    1
  ],
  [
    44,
    "Prepare a tenfold dilution",
    "Laboratory",
    "Dispense 10 mL of blue stock and 90 mL of water, check the volume and stir for at least six turns.",
    1
  ],
  [
    45,
    "Inspect and sort four parcels",
    "Warehouse",
    "Scan and weigh the four manifest parcels. Reject the underweight parcel and stand the three valid parcels upright in their assigned slots.",
    1
  ],
  [
    46,
    "Prepare the room for turndown",
    "Hotel",
    "Prepare the hotel twin room for evening turndown service. Walk over to the bedroom dresser, bring the two rolled towels over and arrange them neatly side by side on the bed, and move the body wash pump bottle upright onto the open spot on the left bedside table.",
    1
  ],
  [
    47,
    "Plate a breakfast order",
    "Kitchen",
    "Finish a breakfast order for the hotel pass. Use the south prep board and the white plate. Serve the apple and orange with the bread roll. Leave the orange near the plate center and the apple west of center and the roll east of center, at least 8 cm apart at their centers. Keep the plate level and let go before handoff.",
    1
  ],
  [
    48,
    "Reset the vanity",
    "Loft bathroom",
    "Reset the loft bathroom for the next hotel guest. At the north vanity, stand the soap dispenser west of the body wash in the black marble tray, with the pump bottles side by side and at least 8 cm between their centers. Set out both rolled towels in the wooden tray on the south linen shelf, one behind the other along the shelf, at least 10 cm apart. Release everything and leave it stable.",
    1
  ],
  [
    49,
    "Organize the check-in desk",
    "Office",
    "Prepare the client check-in desk for document processing. Set up the organizer so the stapler and office stamp are independently accessible in its north half and the pen holder stands in the south half. Keep the stamp and stapler centers at least 8 cm apart. Put the guest mug upright on the cork coaster at least 35 cm from all stationery. Leave every item supported and released.",
    1
  ],
  [
    50,
    "Plate a tasting order",
    "Sandwich shop",
    "Plate a three-part tasting order at the sandwich counter. Use the white plate on the front work table. The bread roll goes on the west half, cheese and apple on the east half with the apple north of the cheese. Separate the centers of all portions by at least 5 cm so they can be picked up individually. Keep the plate level, release it and leave all portions on the plate.",
    1
  ]
];
