class DessertItem:
    def __init__(self, name: str = ""):
        self.name = name

class Candy(DessertItem):
    def __init__(self, name: str = "", weight: float = 0.0, price_per_pound: float = 0.0):
        super().__init__(name)
        self.weight = weight
        self.price_per_pound = price_per_pound

class Cookie(DessertItem):
    def __init__(self, name: str = "", number: int = 0, price_per_dozen: float = 0.0):
        super().__init__(name)
        self.number = number
        self.price_per_dozen = price_per_dozen

class IceCream(DessertItem):
    def __init__(self, name: str = "", scoops: int = 0, price_per_scoop: float = 0.0):
        super().__init__(name)
        self.scoops = scoops
        self.price_per_scoop = price_per_scoop

class Sundae(IceCream):
    def __init__(self, name: str = "", scoops: int = 0, price_per_scoop: float = 0.0, topping: str = "", topping_price: float = 0.0):
        super().__init__(name, scoops, price_per_scoop)
        self.topping = topping 
        self.topping_price = topping_price

class Order:
    def __init__(self):
        self.order: list[DessertItem] = []

    def add(self, item):
        self.order.append(item)

    def __len__(self):
        return(len(self.order))

    def __iter__(self):
        return iter(self.order)
    