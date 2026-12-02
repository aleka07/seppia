if(NOT DEFINED INPUT OR NOT DEFINED OUTPUT)
  message(FATAL_ERROR "GenerateShortlist.cmake requires -DINPUT=... and -DOUTPUT=...")
endif()

get_filename_component(_out_dir "${OUTPUT}" DIRECTORY)
file(MAKE_DIRECTORY "${_out_dir}")

file(READ "${INPUT}" _hex HEX)
string(REGEX REPLACE "([0-9a-f][0-9a-f])([0-9a-f][0-9a-f])([0-9a-f][0-9a-f])([0-9a-f][0-9a-f])" "0x\\4\\3\\2\\1u," _words "${_hex}")
string(REGEX REPLACE "((0x[0-9a-f]{8}u,){8})" "\\1\n" _lines "${_words}")
file(WRITE "${OUTPUT}" "${_lines}\n")
