project('multi-cdist')

py = import('python').find_installation(pure: false)
cdist_source = 'src/multi_cdist/_src.py'

custom_target('_pythran',
  input: cdist_source,
  output: '_pythran' + py.get_variable('EXT_SUFFIX'),
  command: [find_program('pythran'), '@INPUT@', '-o', '@OUTPUT@'],
  install: true,
  install_dir: py.get_install_dir() / 'multi_cdist',
)

py.install_sources(
  'src/multi_cdist/__init__.py',
  cdist_source,
  subdir: 'multi_cdist'
)
