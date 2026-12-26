project('multi-cdist')

py = import('python').find_installation(pure: false)

custom_target('_pythran',
  input: ['_src.py'],
  output: '_pythran' + py.get_variable('EXT_SUFFIX'),
  command: [find_program('pythran'),  '@INPUT', '-o', '@OUTPUT'],
  install: true,
  install_dir: py.get_install_dir() / 'multi_cdist',
)

py.install_sources(
  'src/multi_cdist/__init__.py',
  'src/multi_cdist/_src.py',
  subdir: 'multi_cdist'
)
