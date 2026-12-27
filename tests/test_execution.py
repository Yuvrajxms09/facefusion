from facefusion.execution import create_value_and_unit


def test_create_value_and_unit_accepts_integer_values() -> None:
	assert create_value_and_unit('4096 MiB') == { 'value': 4096, 'unit': 'MiB' }


def test_create_value_and_unit_accepts_decimal_values() -> None:
	assert create_value_and_unit('33.94 C') == { 'value': 33.94, 'unit': 'C' }


def test_create_value_and_unit_rejects_invalid_values() -> None:
	assert create_value_and_unit('not-a-number C') is None
	assert create_value_and_unit('4096') is None
