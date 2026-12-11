from dessert import DessertItem, Candy, Cookie, IceCream, Sundae


def test_dessert_item_default():
    item = DessertItem()
    assert item.name == ""


def test_dessert_item_given():
    item = DessertItem("candy")
    assert item.name == "candy"


def test_dessert_item_updated():
    item = DessertItem()
    item.name = "candy"
    assert item.name == "candy"


def test_candy_default():
    item = Candy()
    assert item.name == ""
    assert item.weight == 0.0
    assert item.price_per_pound == 0.0


def test_candy_given():
    item = Candy("candy", 1.1, 1.0)
    assert item.name == "candy"
    assert item.weight == 1.1
    assert item.price_per_pound == 1.0


def test_candy_updated():
    item = Candy()
    item.name = "candy"
    item.weight = 1.1
    item.price_per_pound = 1.0
    assert item.name == "candy"
    assert item.weight == 1.1
    assert item.price_per_pound == 1.0


def test_cookie_default():
    item = Cookie()
    assert item.name == ""
    assert item.number == 0
    assert item.price_per_dozen == 0.0


def test_cookie_given():
    item = Cookie("chocolate chip", 12, 2.5)
    assert item.name == "chocolate chip"
    assert item.number == 12
    assert item.price_per_dozen == 2.5


def test_cookie_updated():
    item = Cookie()
    item.name = "chocolate chip"
    item.number = 12
    item.price_per_dozen = 2.5
    assert item.name == "chocolate chip"
    assert item.number == 12
    assert item.price_per_dozen == 2.5


def test_ice_cream_default():
    item = IceCream()
    assert item.name == ""
    assert item.scoops == 0
    assert item.price_per_scoop == 0.0


def test_ice_cream_given():
    item = IceCream("vanilla", 2, 1.25)
    assert item.name == "vanilla"
    assert item.scoops == 2
    assert item.price_per_scoop == 1.25


def test_ice_cream_updated():
    item = IceCream()
    item.name = "vanilla"
    item.scoops = 2
    item.price_per_scoop = 1.25
    assert item.name == "vanilla"
    assert item.scoops == 2
    assert item.price_per_scoop == 1.25


def test_sundae_default():
    item = Sundae()
    assert item.name == ""
    assert item.scoops == 0
    assert item.price_per_scoop == 0.0
    assert item.topping == ""
    assert item.topping_price == 0.0


def test_sundae_given():
    item = Sundae("vanilla", 2, 1.25, "hot fudge", 0.75)
    assert item.name == "vanilla"
    assert item.scoops == 2
    assert item.price_per_scoop == 1.25
    assert item.topping == "hot fudge"
    assert item.topping_price == 0.75


def test_sundae_updated():
    item = Sundae()
    item.name = "vanilla"
    item.scoops = 2
    item.price_per_scoop = 1.25
    item.topping = "hot fudge"
    item.topping_price = 0.75
    assert item.name == "vanilla"
    assert item.scoops == 2
    assert item.price_per_scoop == 1.25
    assert item.topping == "hot fudge"
    assert item.topping_price == 0.75
