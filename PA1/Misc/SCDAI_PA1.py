class SegAgent(Agent):
    def __init__(self, unique_id, model, atype, tlevel, strategy):
        super().__init__(unique_id, model)
        self.atype = atype  # Type of agent Red or Blue
        self.tlevel = tlevel  # Tolerance level Light , Plae or Dark
        self.satisfy = False  
        self.strategy = strategy  
        self.moves = 0  
        self.postype = None  # Position type corner, edge or center

    def getpostype(self):  # it is used to get the position of the agent in the grid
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
            if self.shouldmove(): 
                self.move()
            else:
                self.satisfy = True  

    def getsatisfaction(self): # it calculates the satisfaction score based on the similar sub types in the neighborhood
        neighbors = self.model.grid.get_neighbors(self.pos, moore=True, include_center=False)
        if not neighbors:
            return 1.0  
        samesubtypes = 0
        for n in neighbors:
            if n.tlevel == self.tlevel:
                samesubtypes += 1
       
        satscore = samesubtypes / len(neighbors)

        return satscore

    def shouldmove(self): # it checks if the agent has to move or not based on the tolerance and diversity
        neighbors = self.model.grid.get_neighbors(self.pos, moore=True, include_center=False)
        if not neighbors:
            return False  

        differtype = 0
        for n in neighbors:
            if n.atype != self.atype:
                differtype += 1

        div = differtype / len(neighbors)

        thresholds = {'Light': 0.75, 'Pale': 0.50, 'Dark': 0.25}
        tol = thresholds.get(self.tlevel, 0.50)

        return div > tol  

    def move(self):
    # Current satisfaction before moving
      currsat = self.getsatisfaction()

      if self.strategy == 'random':
        self.move_random()
      elif self.strategy == 'higher_satisfaction':
        if not self.move_random_high_satisfaction(currsat):
            self.move_random()
      elif self.strategy == 'nearest_higher_satisfaction':
        if not self.move_nearest_high_satisfaction(currsat):
            self.move_random()

    def move_random(self): # Move to a random empty cell
        emptycell = []
        for c in self.model.grid.empties:
             emptycell.append(c)
        if emptycell:
            newpos = self.random.choice(emptycell)
            self.model.grid.move_agent(self, newpos)
            self.moves += 1

    def move_random_high_satisfaction(self, currsat): # Move to a random cell that has higher satisfaction
      emptycell = []
      for c in self.model.grid.empties:
        emptycell.append(c)
      viablemoves = []
      for c in emptycell:
        neighbors = self.model.grid.get_neighbors(c, moore=True, include_center=False)
        if neighbors:
              samesubtype = 0
              for n in neighbors:
                if n.tlevel == self.tlevel:
                    samesubtype += 1
              satscore = samesubtype / len(neighbors)
              if satscore >= 0.4:
                  viablemoves.append(c)

      if viablemoves:
          newpos = self.random.choice(viablemoves)
          self.model.grid.move_agent(self, newpos)
          newsat = self.getsatisfaction()
          if newsat >= currsat:
              self.moves += 1
              return True 
          else:
              self.model.grid.move_agent(self, self.pos)
              return False
      return False  

    def move_nearest_high_satisfaction(self, currsat): # Move to the nearest cell that has higher satisfaction
      emptycell = []
      for c in self.model.grid.empties:
        emptycell.append(c)
      viablemoves = []
      for c in emptycell:
        neighbors = self.model.grid.get_neighbors(c, moore=True, include_center=False)
        if neighbors:
            samesubtype = 0
            for n in neighbors:
                if n.tlevel == self.tlevel:
                    samesubtype += 1
            satscore = samesubtype / len(neighbors)
            if satscore >= 0.4:
                dist = self.distance(self.pos, c)
                viablemoves.append((dist, c))

      viablemoves.sort(key=lambda x: x[0])

      if viablemoves:
        newpos = viablemoves[0][1]
        self.model.grid.move_agent(self, newpos)
        newsat = self.getsatisfaction()
        if newsat >= currsat:
            self.moves += 1
            return True  
        else:
            self.model.grid.move_agent(self, self.pos)
            return False
      return False  

    def distance(self, pos1, pos2): # Calculate Manhattan distance between two points
        x1, y1 = pos1
        x2, y2 = pos2
        return abs(x1 - x2) + abs(y1 - y2)


class SegModel(Model):
    def __init__(self, N, w, h, d, stype, strategy, maxiter=1000):
        super().__init__()
        self.acount = N
        self.grid = SingleGrid(w, h, True)  
        self.schedule = RandomActivation(self)  
        self.running = True
        self.maxiter = maxiter  
        self.itercount = 0  
        self.movesiniter = 0  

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

        self.datacollector = DataCollector(
      {
        "Average Satisfaction": lambda m: self.avgsat(),
        "Light Satisfaction": lambda m: self.subtypesat('Light'),
        "Pale Satisfaction": lambda m: self.subtypesat('Pale'),
        "Dark Satisfaction": lambda m: self.subtypesat('Dark'),
        "Homophily Type": lambda m: self.homotype(),
        "Homophily Subtype": lambda m: self.homosubtype()
     }
  )

    def allocateT(self, stype): #It allocates an agent's type based on the society type 
        if stype == 'Tolerant':
            return self.random.choices(['Light', 'Pale', 'Dark'], weights=[50, 25, 25])[0]
        elif stype == 'Neutral':
            return self.random.choices(['Pale', 'Light', 'Dark'], weights=[50, 25, 25])[0]
        else:
            return self.random.choices(['Dark', 'Light', 'Pale'], weights=[50, 25, 25])[0]

    def possat(self, postype): #It calculates the average satisfaction score of all agents
        satscores = []
        for a in self.schedule.agents:
            if a.postype == postype:
                satscores.append(a.getsatisfaction())
        return sum(satscores) / len(satscores) if satscores else 0

    def avgsat(self): # it calculates the average satisfaction score
        satscores = []
        for a in self.schedule.agents:
            s = a.getsatisfaction()
            satscores.append(s)
        if len(satscores)>0:
            return sum(satscores) / len(satscores)
        else:
            return 0

    def subtypesat(self, tlevel): #it calculatesthe satisfaction for sub types
      satscores = []
      for a in self.schedule.agents:
            if a.tlevel == tlevel:
                s = a.getsatisfaction()
                satscores.append(s)
      if len(satscores)>0:
            return sum(satscores) / len(satscores)
      else:
          return 0

    def posdiv(self, postype): # it calculates the diversity for positions of agents
        divscores = []
        for a in self.schedule.agents:
            if a.postype == postype:
                neighbors = self.grid.get_neighbors(a.pos, moore=True, include_center=False)
                if neighbors:
                    sametype = 0
                    for n in neighbors:
                        if n.atype == a.atype:
                          sametype += 1
                    div = (len(neighbors) - sametype) / len(neighbors)
                    divscores.append(div)
        if divscores:
            return sum(divscores) / len(divscores) 
        else:
            return  0

    def posmoves(self, postype): # it calculates the avg no. of moves made by agents that belong to a specific postype
        moves = []
        for a in self.schedule.agents:
            if a.postype == postype:
                moves.append(a.moves)
        if moves:
            return sum(moves) / len(moves)
        else:
            return 0

    def step(self):
      self.datacollector.collect(self)
      self.schedule.step()
      self.itercount += 1  
      allsatisfy = all(a.satisfy for a in self.schedule.agents)
      if allsatisfy or self.itercount >= self.maxiter:
        self.running = False

    def homophily(self): # it calculates the homophily
        divtypes = []
        for a in self.schedule.agents:
            neighbors = self.grid.get_neighbors(a.pos, moore=True, include_center=False)
            if neighbors:
                sametype = 0
                for n in neighbors:
                    if n.atype == a.atype:
                        sametype+=1
                div = (len(neighbors) - sametype) / len(neighbors)
                divtypes.append(div)
        if divtypes:
            return sum(divtypes) / len(divtypes)
        else:
            return 0


    def homotype(self):  # it calculates homophily for each type
        types = set(agent.atype for agent in self.schedule.agents)
        homotype = {}

        for atype in types:
            divscores = []
            for a in self.schedule.agents:
                if a.atype == atype:
                    neighbors = self.grid.get_neighbors(a.pos, moore=True, include_center=False)
                    if neighbors:
                        sametype = 0
                        for n in neighbors:
                          if n.atype == a.atype:
                             sametype+=1
                        div = (len(neighbors) - sametype) / len(neighbors)
                        divscores.append(div)
            if divscores:
                homotype[atype] = sum(divscores) / len(divscores)
            else:
                homotype[atype] = 0


        return homotype

    def homosubtype(self):  # it calculates homophily for each subtype
        subtypes = set(agent.tlevel for agent in self.schedule.agents)
        homosubtype = {}

        for tlevel in subtypes:
            divscores = []
            for a in self.schedule.agents:
                if a.tlevel == tlevel:
                    neighbors = self.grid.get_neighbors(a.pos, moore=True, include_center=False)
                    if neighbors:
                        samesubtype = 0
                        for n in neighbors:
                          if n.tlevel == a.tlevel:
                             samesubtype+=1
                        div = (len(neighbors) - samesubtype) / len(neighbors)
                        divscores.append(div)
            if divscores:
                homosubtype[tlevel] = sum(divscores) / len(divscores)
            else:
                homosubtype[tlevel] = 0
        return homosubtype

    def plotg(self, title="State"):
        color_map = {
            ('Red', 'Light'): [1, 0.6, 0.6],  
            ('Red', 'Pale'): [1, 0.2, 0.2],  
            ('Red', 'Dark'): [0.6, 0, 0],  
            ('Blue', 'Light'): [0.6, 0.6, 1], 
            ('Blue', 'Pale'): [0.2, 0.2, 1],  
            ('Blue', 'Dark'): [0, 0, 0.6],  
            'Empty': [1, 1, 1]  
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

    model.plotg(title="Initial State")

    avgsat_iter = []
    homotype_data = []
    homosubtype_data = []

    # Calculate average satisfaction for the initial state
    initavgsat = model.avgsat()
    avgsat_iter.append(initavgsat)
    print(f"Initial average satisfaction for {stype} society with {d*100}% density: {initavgsat}")

    # Simulation loop
    while model.running and step_count < max_steps:
        model.step()
        step_count += 1
        avgsat_iter.append(model.avgsat())
        homotype_data.append(model.homotype())
        homosubtype_data.append(model.homosubtype())

    print(f"Average satisfaction at each iteration: {avgsat_iter}")
    print(f"Homophily by Type at end of simulation for {stype} society: {model.homotype()}")
    print(f"Homophily by Subtype at end of simulation for {stype} society: {model.homosubtype()}")


    # Collecting the final metrics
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

    # Calculating the total and average number of moves per agent
    totalmoves = sum(agent.moves for agent in model.schedule.agents)
    avgmoves = totalmoves / acount if acount > 0 else 0

    print(f"Total number of moves: {totalmoves}")
    print(f"Average number of moves per agent: {avgmoves}")
    print(f"Number of steps to reach equilibrium: {step_count}")

    # Collect the data
    data = model.datacollector.get_model_vars_dataframe()

    # Plot Average Satisfaction
    plt.figure(figsize=(10, 6))
    plt.plot(data['Average Satisfaction'], label='Average Satisfaction')
    plt.title('Average Satisfaction Over Time')
    plt.xlabel('Iterations')
    plt.ylabel('Average Satisfaction Score')
    plt.legend()
    plt.grid(True)
    plt.show()

    # Plot Homophily by Type over iterations
    plt.figure(figsize=(10, 6))
    for atype in homotype_data[0].keys():  # Assuming the keys of the first dict are the types
        plt.plot([h[atype] for h in homotype_data], label=f"Homophily Type: {atype}")
    plt.title('Homophily by Type Over Time')
    plt.xlabel('Iterations')
    plt.ylabel('Homophily Score')
    plt.legend()
    plt.grid(True)
    plt.show()

    # Plot Homophily by Subtype over iterations
    plt.figure(figsize=(10, 6))
    for tlevel in homosubtype_data[0].keys():  # Assuming the keys of the first dict are the subtypes
        plt.plot([h[tlevel] for h in homosubtype_data], label=f"Homophily Subtype: {tlevel}")
    plt.title('Homophily by Subtype Over Time')
    plt.xlabel('Iterations')
    plt.ylabel('Homophily Score')
    plt.legend()
    plt.grid(True)
    plt.show()

    # Visualize the final grid
    model.plotg(title="Final State following Norms")

    result = {
        'society': stype,
        'density': d,
        'strategy': relocation_strategy,
        'initial_average_satisfaction': initavgsat,
        'final_average_satisfaction': final_avg_satisfaction,
        'avgsatiter': avgsat_iter,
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
        'total_moves': totalmoves,
        'homotype': homotype_data[-1],  
        'homosubtype': homosubtype_data[-1], 
        'Light Satisfaction': data['Light Satisfaction'].values,
        'Pale Satisfaction': data['Pale Satisfaction'].values,
        'Dark Satisfaction': data['Dark Satisfaction'].values
    }

    return result

def plotsathomo(results):
    societies = ['Tolerant', 'Neutral', 'Intolerant']

    for society in societies:
        sresults = []
        for r in results:
            if r['society'] == society:
                sresults.append(r)

        # Plot Satisfaction Score for the current society
        plt.figure(figsize=(10, 6))
        for i, result in enumerate(sresults):
            avgsat_iter = result['avgsatiter']
            label = f"Run {i + 1}, Density {result['density']*100:.1f}%, Strategy {result['strategy']}"
            plt.plot(avgsat_iter, label=label)

        plt.title(f"{society} Society - Satisfaction Scores")
        plt.xlabel("Iterations")
        plt.ylabel("Satisfaction Score")
        plt.legend()
        plt.grid(True)
        plt.show()

        # Plot Satisfaction by Subtype for the current society
        plt.figure(figsize=(10, 6))
        for i, result in enumerate(sresults):
            label = f"Run {i + 1}, Density {result['density']*100:.1f}%, Strategy {result['strategy']}"
            plt.plot(result['Light Satisfaction'], label=f"Light - {label}")
            plt.plot(result['Pale Satisfaction'], label=f"Pale - {label}")
            plt.plot(result['Dark Satisfaction'], label=f"Dark - {label}")

        plt.title(f"{society} Society - Satisfaction Scores by Subtype")
        plt.xlabel("Iterations")
        plt.ylabel("Satisfaction Score by Subtype")
        plt.legend()
        plt.grid(True)
        plt.show()

        # Plot Homophily by Type for the current society
        plt.figure(figsize=(10, 6))
        for i, result in enumerate(sresults):
            homotype = result['homotype']
            label = f"Run {i + 1}, Density {result['density']*100:.1f}%, Strategy {result['strategy']}"
            for atype, score in homotype.items():
                plt.plot([score] * len(result['avgsatiter']), label=f"{atype} Homophily - {label}")

        plt.title(f"{society} Society - Homophily by Type")
        plt.xlabel("Iterations")
        plt.ylabel("Homophily by Type")
        plt.legend()
        plt.grid(True)
        plt.show()

        # Plot Homophily by Subtype for the current society
        plt.figure(figsize=(10, 6))
        for i, result in enumerate(sresults):
            homosubtype = result['homosubtype']
            label = f"Run {i + 1}, Density {result['density']*100:.1f}%, Strategy {result['strategy']}"
            for tlevel, score in homosubtype.items():
                plt.plot([score] * len(result['avgsatiter']), label=f"{tlevel} Homophily - {label}")

        plt.title(f"{society} Society - Homophily by Subtype")
        plt.xlabel("Iterations")
        plt.ylabel("Homophily by Subtype")
        plt.legend()
        plt.grid(True)
        plt.show()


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
plotsathomo(results)