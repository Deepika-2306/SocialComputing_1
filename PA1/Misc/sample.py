from mesa import Model
from mesa.agent import Agent
from mesa.space import SingleGrid
from mesa.datacollection import DataCollector
from mesa.time import RandomActivation
import random
import matplotlib.pyplot as plt
import numpy as np


class SegAgent(Agent):
    def __init__(self, unique_id, model, atype, tlevel, strategy):
        super().__init__(unique_id, model)
        self.atype = atype  # Type of agent ('Red' or 'Blue')
        self.tlevel = tlevel  # Tolerance level ('Light', 'Pale', 'Dark')
        self.satisfy = False  # Whether the agent is satisfied
        self.strategy = strategy  # Movement strategy
        self.moves = 0  # Number of moves the agent has made
        self.postype = None  # Position type ('corner', 'edge', 'center')

    def getpostype(self):  # It determines if the agent is at a corner, edge, or center of the grid.
        x, y = self.pos
        if (x == 0 or x == self.model.grid.width - 1) and (y == 0 or y == self.model.grid.height - 1):
            return 'corner'
        elif x == 0 or x == self.model.grid.width - 1 or y == 0 or y == self.model.grid.height - 1:
            return 'edge'
        else:
            return 'center'

    def step(self):
        if self.postype is None:
            self.postype = self.getpostype()

        if not self.satisfy:
            if self.should_move():  # Check if agent should move based on diversity
                self.move()
            else:
                self.satisfy = True  # Check satisfaction

    def calculate_satisfaction(self):
        # Purely calculates the satisfaction score based on similar neighbors
        neighbors = self.model.grid.get_neighbors(self.pos, moore=True, include_center=False)
        if not neighbors:
            return 1.0  # Fully satisfied if there are no neighbors

        similar_subtypes = len([n for n in neighbors if n.tlevel == self.tlevel])
        satisfaction_score = similar_subtypes / len(neighbors)

        return satisfaction_score

    def should_move(self):
        # Check whether the agent should move based on tolerance and diversity
        neighbors = self.model.grid.get_neighbors(self.pos, moore=True, include_center=False)
        if not neighbors:
            return False  # No neighbors, so no need to move

        different_type = len([n for n in neighbors if n.atype != self.atype])
        diversity = different_type / len(neighbors)

        tolerance_thresholds = {'Light': 0.75, 'Pale': 0.50, 'Dark': 0.25}
        tolerance = tolerance_thresholds.get(self.tlevel, 0.50)

        return diversity > tolerance  # Move if diversity exceeds tolerance

    def move(self):
        if self.strategy == 'random':
            self.move_random()
        elif self.strategy == 'higher_satisfaction':
            self.move_random_high_satisfaction()
        elif self.strategy == 'nearest_higher_satisfaction':
            self.move_nearest_high_satisfaction()

    def move_random(self):
        # Move to a random empty cell
        emptycell = [c for c in self.model.grid.empties]
        if emptycell:
            newpos = self.random.choice(emptycell)
            self.model.grid.move_agent(self, newpos)
            self.moves += 1

    def move_random_high_satisfaction(self):
        # Move to a random cell that has higher satisfaction
        emptycell = [c for c in self.model.grid.empties]
        viablemoves = []
        for c in emptycell:
            neighbors = self.model.grid.get_neighbors(c, moore=True, include_center=False)
            if neighbors:
                same_subtype = len([n for n in neighbors if n.tlevel == self.tlevel])
                satisfaction_score = same_subtype / len(neighbors)
                if satisfaction_score >= 0.4:
                    viablemoves.append(c)

        if viablemoves:
            newpos = self.random.choice(viablemoves)
            self.model.grid.move_agent(self, newpos)
            self.moves += 1

    def move_nearest_high_satisfaction(self):
        # Move to the nearest cell that has higher satisfaction
        emptycell = [c for c in self.model.grid.empties]
        viablemoves = []
        for c in emptycell:
            neighbors = self.model.grid.get_neighbors(c, moore=True, include_center=False)
            if neighbors:
                same_subtype = len([n for n in neighbors if n.tlevel == self.tlevel])
                satisfaction_score = same_subtype / len(neighbors)
                if satisfaction_score >= 0.4:
                    dist = self.distance(self.pos, c)
                    viablemoves.append((dist, c))

        viablemoves.sort(key=lambda x: x[0])

        if viablemoves:
            newpos = viablemoves[0][1]
            self.model.grid.move_agent(self, newpos)
            self.moves += 1

    def distance(self, pos1, pos2):
        # Calculate Manhattan distance between two points
        x1, y1 = pos1
        x2, y2 = pos2
        return abs(x1 - x2) + abs(y1 - y2)


class SegModel(Model):
    def __init__(self, N, w, h, d, stype, strategy, max_iterations=1000):
        super().__init__()
        self.acount = N
        self.grid = SingleGrid(w, h, True)  # Creating a single-grid
        self.schedule = RandomActivation(self)  # Scheduler to activate agents randomly
        self.running = True
        self.max_iterations = max_iterations  # Limit of iterations
        self.iteration_count = 0  # Track the current iteration count
        self.moves_this_iteration = 0  # Track moves within a single iteration
        
        # Creating agents
        for i in range(self.acount):
            if i < N // 2:
                atype = 'Red'
            else:
                atype = 'Blue'
            tlevel = self.allocateT(stype)
            agent = SegAgent(i, self, atype, tlevel, strategy)
            while True:
                x = self.random.randrange(self.grid.width)
                y = self.random.randrange(self.grid.height)
                if self.grid.is_cell_empty((x, y)):
                    self.grid.place_agent(agent, (x, y))
                    break
            self.schedule.add(agent)

        # Setting up data collection
        self.datacollector = DataCollector(
            {
                "Average Satisfaction": lambda m: self.avgsat(),
                "Homophily": lambda m: self.homophily(),
                "Edge Satisfaction": lambda m: self.possat('edge'),
                "Corner Satisfaction": lambda m: self.possat('corner'),
                "Center Satisfaction": lambda m: self.possat('center')
            }
        )

    def allocateT(self, stype):
        if stype == 'Tolerant':
            return self.random.choices(['Light', 'Pale', 'Dark'], weights=[50, 25, 25])[0]
        elif stype == 'Neutral':
            return self.random.choices(['Pale', 'Light', 'Dark'], weights=[50, 25, 25])[0]
        else:
            return self.random.choices(['Dark', 'Light', 'Pale'], weights=[50, 25, 25])[0]

    def possat(self, postype):
        satscores = []
        for a in self.schedule.agents:
            if a.postype == postype:
                satscores.append(a.calculate_satisfaction())
        return sum(satscores) / len(satscores) if satscores else 0

    def avgsat(self):
        satscores = [a.calculate_satisfaction() for a in self.schedule.agents]
        return sum(satscores) / len(satscores) if satscores else 0

    def posdiv(self, postype):
        divscores = []
        for a in self.schedule.agents:
            if a.postype == postype:
                neighbors = self.grid.get_neighbors(a.pos, moore=True, include_center=False)
                if neighbors:
                    sametype = len([n for n in neighbors if n.atype == a.atype])
                    div = (len(neighbors) - sametype) / len(neighbors)
                    divscores.append(div)
        return sum(divscores) / len(divscores) if divscores else 0

    def posmoves(self, postype):
        moves = [agent.moves for agent in self.schedule.agents if agent.postype == postype]
        return sum(moves) / len(moves) if moves else 0

    # def step(self):
    #     # Count how many agents moved in this step
    #     self.moves_this_iteration = 0

    #     self.datacollector.collect(self)
    #     self.schedule.step()

    #     for agent in self.schedule.agents:
    #         if agent.moves > 0:
    #             self.moves_this_iteration += 1

    #     # Check if equilibrium is reached or max iterations
    #     self.iteration_count += 1
    #     if self.iteration_count >= self.max_iterations or self.moves_this_iteration == 0:
    #         self.running = False  # Stop the model

    def step(self):
      self.datacollector.collect(self)
      self.schedule.step()
      self.iteration_count += 1  # Track the number of iterations

    # Check if all agents are satisfied
      all_satisfied = all(agent.satisfy for agent in self.schedule.agents)

    # Stop the simulation if all agents are satisfied or max iterations reached
      if all_satisfied or self.iteration_count >= self.max_iterations:
        self.running = False

    def homophily(self):
        divtypes = []
        for a in self.schedule.agents:
            neighbors = self.grid.get_neighbors(a.pos, moore=True, include_center=False)
            if neighbors:
                sametype = len([n for n in neighbors if n.atype == a.atype])
                div = (len(neighbors) - sametype) / len(neighbors)
                divtypes.append(div)
        return sum(divtypes) / len(divtypes) if divtypes else 0

    def homotype(self):  # Calculate homophily for each type
        types = set(agent.atype for agent in self.schedule.agents)
        homotype = {}

        for atype in types:
            divscores = []
            for a in self.schedule.agents:
                if a.atype == atype:
                    neighbors = self.grid.get_neighbors(a.pos, moore=True, include_center=False)
                    if neighbors:
                        sametype = len([n for n in neighbors if n.atype == a.atype])
                        div = (len(neighbors) - sametype) / len(neighbors)
                        divscores.append(div)

            homotype[atype] = sum(divscores) / len(divscores) if divscores else 0

        return homotype

    def homosubtype(self):  # Calculate homophily for each subtype
        subtypes = set(agent.tlevel for agent in self.schedule.agents)
        homosubtype = {}

        for tlevel in subtypes:
            divscores = []
            for a in self.schedule.agents:
                if a.tlevel == tlevel:
                    neighbors = self.grid.get_neighbors(a.pos, moore=True, include_center=False)
                    if neighbors:
                        same_subtype = len([n for n in neighbors if n.tlevel == a.tlevel])
                        div = (len(neighbors) - same_subtype) / len(neighbors)
                        divscores.append(div)

            homosubtype[tlevel] = sum(divscores) / len(divscores) if divscores else 0

        return homosubtype

    def plotg(self, title="State"):
        color_map = {
            ('Red', 'Light'): [1, 0.6, 0.6],  # Light Red
            ('Red', 'Pale'): [1, 0.2, 0.2],  # Pale Red
            ('Red', 'Dark'): [0.6, 0, 0],  # Dark Red
            ('Blue', 'Light'): [0.6, 0.6, 1],  # Light Blue
            ('Blue', 'Pale'): [0.2, 0.2, 1],  # Pale Blue
            ('Blue', 'Dark'): [0, 0, 0.6],  # Dark Blue
            'Empty': [1, 1, 1]  # Empty cells
        }
        grid_data = np.ones((self.grid.width, self.grid.height, 3))
        for (content, (x, y)) in self.grid.coord_iter():
            if content:
                agent = content
                color = color_map.get((agent.atype, agent.tlevel), [0, 0, 0])
                grid_data[x, y] = color
            else:
                grid_data[x, y] = color_map['Empty']

        plt.imshow(grid_data)
        plt.title(title)
        plt.show()


def run_experiment(population, d, stype, max_steps=1000, relocation_strategy='random'):
    w, h = 50, 50
    acount = int(w * h * d)
    model = SegModel(acount, w, h, d, stype, relocation_strategy)
    step_count = 0

    # Visualize initial state
    model.plotg(title="Initial State")

    avgsat_iter = []

    # Calculate average satisfaction for the initial state
    initial_avg_satisfaction = model.avgsat()
    avgsat_iter.append(initial_avg_satisfaction)
    print(f"Initial average satisfaction for {stype} society with {d*100}% density: {initial_avg_satisfaction}")

    # Simulation loop
    while model.running and step_count < max_steps:
        model.step()
        step_count += 1
        avgsat_iter.append(model.avgsat())

    print(f"Average satisfaction at each iteration: {avgsat_iter}")

    # Collect the final metrics
    final_avg_satisfaction = model.avgsat()
    homophily = model.homophily()
    edge_satisfaction = model.possat('edge')
    corner_satisfaction = model.possat('corner')
    center_satisfaction = model.possat('center')

    # Diversity by position
    edge_diversity = model.posdiv('edge')
    corner_diversity = model.posdiv('corner')
    center_diversity = model.posdiv('center')

    # Moves by position
    edge_moves = model.posmoves('edge')
    corner_moves = model.posmoves('corner')
    center_moves = model.posmoves('center')

    print(f"Final average satisfaction for {stype} society with {d*100}% density: {final_avg_satisfaction}")
    print(f"Homophily for {stype} society with {d*100}% density: {homophily}")
    print(f"Edge Satisfaction: {edge_satisfaction}")
    print(f"Corner Satisfaction: {corner_satisfaction}")
    print(f"Center Satisfaction: {center_satisfaction}")

    print(f"Edge Diversity: {edge_diversity}")
    print(f"Corner Diversity: {corner_diversity}")
    print(f"Center Diversity: {center_diversity}")

    print(f"Edge Moves: {edge_moves}")
    print(f"Corner Moves: {corner_moves}")
    print(f"Center Moves: {center_moves}")

    # Calculate the total and average number of moves per agent
    totalmoves = sum(agent.moves for agent in model.schedule.agents)
    avgmoves = totalmoves / acount if acount > 0 else 0

    print(f"Total number of moves: {totalmoves}")
    print(f"Average number of moves per agent: {avgmoves}")
    print(f"Number of steps to reach equilibrium: {step_count}")

    # Collect and plot the data
    data = model.datacollector.get_model_vars_dataframe()
    data.plot()
    plt.show()

    # Visualize the final grid
    model.plotg(title="Final State following Norms")

    # Collect results for analysis
    result = {
        'society': stype,
        'density': d,
        'strategy': relocation_strategy,
        'initial_average_satisfaction': initial_avg_satisfaction,
        'final_average_satisfaction': final_avg_satisfaction,
        'average_satisfaction_per_iteration': avgsat_iter,
        'homophily': homophily,
        'edge_satisfaction': edge_satisfaction,
        'corner_satisfaction': corner_satisfaction,
        'center_satisfaction': center_satisfaction,
        'edge_diversity': edge_diversity,
        'corner_diversity': corner_diversity,
        'center_diversity': center_diversity,
        'edge_moves': edge_moves,
        'corner_moves': corner_moves,
        'center_moves': center_moves,
        'total_moves': totalmoves
    }

    return result


def run_all_experiments():
    societies = ['Tolerant', 'Neutral', 'Intolerant']
    densities = [0.8, 0.5, 0.2]
    strategies = ['random', 'higher_satisfaction', 'nearest_higher_satisfaction']
    results = []

    for stype in societies:
        for d in densities:
            for strategy in strategies:
                print(f"Running experiment for {stype} society with {d*100}% density using {strategy} strategy")
                result = run_experiment(2500, d, stype, max_steps=1000, relocation_strategy=strategy)
                results.append(result)

    return results


# Run all experiments and collect results
results = run_all_experiments()
