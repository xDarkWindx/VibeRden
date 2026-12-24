/* Layout of a homebrew file: code, constants, data, each on its own pages, header in the first 0x80. */
ENTRY(_start)
PHDRS { code PT_LOAD FLAGS(5); constants PT_LOAD FLAGS(4); data PT_LOAD FLAGS(6); dynamic PT_DYNAMIC FLAGS(6); }
SECTIONS {
  . = 0;
  __image_base = .;
  .text : { . += 0x80; KEEP(*(.text.head)) *(.text .text.*) . = ALIGN(0x1000); } :code
  .rodata : { *(.rodata .rodata.*) } :constants
  .rela.dyn : { __rela_start = .; *(.rela .rela.*) __rela_end = .; } :constants
  .hash : { *(.hash) } :constants
  .gnu.hash : { *(.gnu.hash) } :constants
  .dynsym : { *(.dynsym) } :constants
  .dynstr : { *(.dynstr) } :constants
  . = ALIGN(0x1000);
  .data : { *(.data.rel.ro .data.rel.ro.*) *(.data .data.*) *(.got .got.*) } :data
  .dynamic : { *(.dynamic) } :data :dynamic
  . = ALIGN(0x1000);
  .bss : { *(.bss .bss.*) . = ALIGN(0x1000); } :data
  /DISCARD/ : { *(.eh_frame .eh_frame_hdr .comment .note.* .ARM.*) }
}
